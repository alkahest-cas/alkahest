mod group;
use alkahest_core::{
    adjoint_system as core_adjoint_system,
    cad_lift as core_cad_lift,
    cad_project as core_cad_project,
    // Rational-function cancel/together
    cancel as core_cancel,
    capacitor as core_capacitor,
    // Phase 21 — JIT
    decide_expr as core_decide_expr,
    emit_expr_c as core_emit_expr_c,
    emit_expr_c_vec as core_emit_expr_c_vec,
    emit_horner_c as core_emit_horner_c,
    eval_interp_real as core_eval_interp_real,
    factor_univariate_mod_p_with_unit as core_factor_univariate_mod_p_with_unit,
    // V2-3 — Sparse interpolation and sparse modular GCD
    gcd_sparse_modular as core_gcd_sparse_modular,
    ground as core_ground,
    guess_integer_relation as core_guess_integer_relation,
    // Phase 24 — Horner form
    horner as core_horner,
    jacobian as core_jacobian,
    jit_available as core_jit_available,
    lattice_reduce_rows as core_lattice_reduce_rows,
    lattice_reduce_rows_with_delta as core_lattice_reduce_rows_with_delta,
    lower_to_first_order as core_lower_to_first_order,
    pantelides_checked as core_pantelides_checked,
    // Phase 27 — poly_normal
    poly_normal as core_poly_normal,
    product_definite as core_product_definite,
    product_indefinite as core_product_indefinite,
    refine_root as core_refine_root,
    residue as core_residue,
    resistor as core_resistor,
    // V2-2 — Resultants and subresultant PRS
    resultant as core_resultant,
    // Parametric Routh–Hurwitz stability conditions
    routh_hurwitz as core_routh_hurwitz,
    // V3-3 — FOFormula / satisfiability
    satisfiable as core_satisfiable,
    sensitivity_system as core_sensitivity_system,
    solve_linear_recurrence_homogeneous as core_solve_linear_recurrence_homogeneous,
    sparse_interpolate as core_sparse_interpolate,
    sparse_interpolate_univariate as core_sparse_interpolate_univariate,
    subresultant_prs as core_subresultant_prs,
    subs as core_subs,
    sum_definite as core_sum_definite,
    sum_indefinite as core_sum_indefinite,
    together as core_together,
    try_emit_stablehlo as core_try_emit_stablehlo,
    try_grad as core_try_grad,
    // V2-4 — Real root isolation
    try_real_roots_symbolic as core_real_roots_symbolic,
    verify_wz_pair_verdict as core_verify_wz_pair_verdict,
    voltage_source as core_voltage_source,
    // Phase 22 — Ball arithmetic
    ArbBall as CoreArbBall,
    // V2-9 — CAD / real QE
    CadError,
    Capabilities,
    CompileCache as CoreCompileCache,
    Component,
    Domain,
    EigenError,
    Event,
    ExprId,
    ExprPool,
    FactorError,
    HybridODE,
    IntervalEval as CoreIntervalEval,
    LatticeError,
    LazyMultiPoly,
    LinearAlgebraError,
    Matrix,
    MatrixError,
    MultiPoly,
    MultiPolyFactorization,
    OdeError,
    Pattern,
    Port,
    PrimitiveRegistry,
    PslqError,
    RationalFunction,
    RealRootError,
    RewriteRule,
    RootInterval as CoreRootInterval,
    Satisfiability as CoreSatisfiability,
    ScalarODE,
    System as AcausalSystem,
    TryRealRootsError,
    UniPoly,
    UniPolyFactorModP,
    UniPolyFactorization,
    WzPair,
    WzVerdict,
    DAE,
    ODE,
};

use alkahest_core::kernel::expr::PredicateKind;
use alkahest_core::kernel::fold_predicates as core_fold_predicates;
use alkahest_core::kernel::ExprData;
use alkahest_core::pattern::{
    match_pattern_with_config as core_match_pattern_with_config, MatchConfig,
};
#[cfg(feature = "cuda")]
use alkahest_core::{compile_cuda as core_compile_cuda, CudaCompiledFn as CoreCudaCompiledFn};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::sync::OnceLock;
// V2-1 — Modular / CRT framework
use alkahest_core::deriv::RewriteStep;
use alkahest_core::modular::{
    lift_crt as core_lift_crt, mignotte_bound as core_mignotte_bound,
    rational_reconstruction as core_rational_reconstruction, reduce_mod as core_reduce_mod,
    select_lucky_prime as core_select_lucky_prime, ModularError, MultiPolyFp,
};
use alkahest_core::{
    apart as core_apart, diff as core_diff, diff_forward as core_diff_forward,
    eval_complex_f64 as core_eval_complex_f64, eval_exact_rational as core_eval_exact_rational,
    eval_f64 as core_eval_f64, eval_interval as core_eval_interval, integrate as core_integrate,
    integrate_definite as core_integrate_definite, load_from, rsolve as core_rsolve,
    series as core_series, simplify as core_simplify, simplify_batch as core_simplify_batch,
    simplify_egraph as core_simplify_egraph, simplify_egraph_with as core_simplify_egraph_with,
    simplify_log_exp as core_simplify_log_exp,
    simplify_trig_normal_form as core_simplify_trig_normal_form,
    verify_antiderivative_status_parametric as core_verify_antiderivative_parametric,
    AlkahestError as AlkahestErrorTrait, AntiderivativeVerification, ApartError,
    AssumptionContext as CoreAssumptionContext, AssumptionError, ComplexF64, DerivedExpr,
    DiffError, EgraphConfig, GaussRat, IntegrationError, IoError,
    LimitDirection as CoreLimitDirection, LimitError, LinearRecurrenceError, PatternRule,
    ProductError, ResidueError, ResultantError, RsolveError, SeriesError, SideCondition,
    SimplifyConfig, SizeCost, SparseGcdError, SparseInterpError, SumError,
};
// Experimental calculus / ODE / transform surface (PyO3 bindings deferred at
// landing time — see PRs #152–#161). These mirror the Rust `experimental`
// re-exports; the Python surface lives under `alkahest.experimental`.
use alkahest_core::calculus::asymptotic::{
    asymptotic_expand as core_asymptotic_expand, AsymptoticError as CoreAsymptoticError,
};
use alkahest_core::calculus::fps::{Fps as CoreFps, FpsError as CoreFpsError};
use alkahest_core::calculus::multilimit::{
    multilimit as core_multilimit, MultiLimit as CoreMultiLimit,
};
use alkahest_core::calculus::puiseux::{
    puiseux_series as core_puiseux_series, PuiseuxError as CorePuiseuxError,
};
use alkahest_core::ode::dsolve::system::DsolveSystemError as CoreDsolveSystemError;
use alkahest_core::ode::dsolve::{
    dsolve_parametric as core_dsolve_parametric, dsolve_with as core_dsolve_with,
    DsolveError as CoreDsolveError, OdeInput as CoreOdeInput,
};
use alkahest_core::ode::numeric::{
    integrate_rk4 as core_integrate_rk4, integrate_rk45 as core_integrate_rk45,
    NumericOdeError as CoreNumericOdeError, OdeTrajectory as CoreOdeTrajectory,
    Rk45Options as CoreRk45Options, Rk4Options as CoreRk4Options,
};
use alkahest_core::ode::series_solve::{
    series_solve as core_series_solve, PointKind as CorePointKind,
    SeriesError as CoreSeriesSolveError, SeriesOde as CoreSeriesOde,
};
use alkahest_core::prob::{
    characteristic_function as core_characteristic_function, expectation as core_expectation,
    expectation_affine as core_expectation_affine,
    take_prob_side_conditions as core_take_prob_side_conditions,
    variance_affine_independent as core_variance_affine_independent, DistKind as CoreDistKind,
    Distribution as CoreDistribution, ProbError as CoreProbError, Support as CoreSupport,
};
// Information theory over the same laws. A separate `use` rather than an edit
// to the block above: this is an append, and an append is what merges.
use alkahest_core::prob::{
    cross_entropy as core_cross_entropy, kl_divergence as core_kl_divergence,
    mutual_information_independent as core_mutual_information_independent,
};
use alkahest_core::transform::{
    fourier_transform as core_fourier_transform, inverse_fourier_transform as core_ifourier,
    inverse_laplace_transform as core_ilaplace, inverse_z_transform as core_iztransform,
    laplace_transform as core_laplace, z_transform as core_ztransform,
    FourierError as CoreFourierError, LaplaceError as CoreLaplaceError,
    ZTransformError as CoreZTransformError,
};
// P1 item 9 — rigorous global bounds (Taylor models / validated numerics)
use alkahest_core::validated::bounds::{
    bound_on_box as core_bound_on_box, verified_integral as core_verified_integral,
    verified_no_roots as core_verified_no_roots, verified_sign as core_verified_sign,
    BoundOptions as CoreBoundOptions, IntegralOptions as CoreIntegralOptions,
    SignPredicate as CoreSignPredicate, Verdict as CoreVerdict,
};
use alkahest_core::validated::ValidatedError as CoreValidatedError;
// P1 item 8 — positivity certificates (SOS / Positivstellensatz)
use alkahest_core::real::sos::{
    nonneg_on_witness as core_nonneg_on_witness, prove_nonneg as core_prove_nonneg,
    prove_nonneg_on as core_prove_nonneg_on, sos_decompose as core_sos_decompose,
    PositivityCertificate as CorePositivityCertificate, PutinarOpts as CorePutinarOpts,
    SosError as CoreSosError, SosOpts as CoreSosOpts,
};
// P1 item 7 — creative telescoping / holonomic (D-finite) machinery
use alkahest_core::holonomic::{
    boundary_term as core_boundary_term, boundary_verdict as core_boundary_verdict,
    natural_limits as core_natural_limits, zeilberger_search as core_zeilberger_search,
    BoundaryStatus as CoreBoundaryStatus, BoundaryVerdict as CoreBoundaryVerdict,
    HolonomicError as CoreHolonomicError, OrderSearch as CoreOrderSearch,
    ZeilbergerOpts as CoreZeilbergerOpts, ZeilbergerResult as CoreZeilbergerResult,
};
// M4(b) — q-analogue creative telescoping (q-Zeilberger)
use alkahest_core::holonomic::qzeil::{
    cyclotomic_polynomial as core_cyclotomic_polynomial,
    q_specialize_at_root_of_unity as core_q_specialize_at_root_of_unity,
    q_zeilberger as core_q_zeilberger, QBoundaryStatus as CoreQBoundaryStatus,
    QCertificate as CoreQCertificate, QHolonomicError as CoreQHolonomicError,
    QRootOfUnitySpecialization as CoreQRootOfUnitySpecialization,
    QZeilbergerOpts as CoreQZeilbergerOpts,
};
// M4 — double-sum (Apagodu–Zeilberger) creative telescoping
use alkahest_core::holonomic::telescoping2d::{
    boundary_status_2d as core_boundary_status_2d, boundary_status_md as core_boundary_status_md,
    telescope2d_search as core_telescope2d_search, telescope_md_search as core_telescope_md_search,
    Telescoping2dError as CoreTelescoping2dError, Telescoping2dOpts as CoreTelescoping2dOpts,
    Telescoping2dResult as CoreTelescoping2dResult, TelescopingMdOpts as CoreTelescopingMdOpts,
    TelescopingMdResult as CoreTelescopingMdResult,
};
// M6 — modular / p-adic evaluation of holonomic sequences
use alkahest_core::holonomic::modular::{
    binomial_mod as core_binomial_mod, ModularError as CoreHolonomicModularError,
    ModularEvaluation as CoreModularEvaluation, ModularRecurrence as CoreModularRecurrence,
};
// M5 — recurrence -> asymptotics (Poincaré–Perron)
use alkahest_core::holonomic::asymptotics::{
    asymptotics_from_recurrence as core_asymptotics_from_recurrence,
    ConnectionConstant as CoreConnectionConstant,
    RecurrenceAsymptotics as CoreRecurrenceAsymptotics,
};
// P1 item 10 — asymptotic expansion at scale
use alkahest_core::calculus::euler_maclaurin::euler_maclaurin as core_euler_maclaurin;
use alkahest_core::calculus::singularity::coefficient_asymptotics as core_coefficient_asymptotics;
// V3-1 — Integer number theory
use alkahest_core::number_theory::{
    isprime as nt_isprime, jacobi_symbol as nt_jacobi_symbol, nextprime as nt_nextprime,
    nthroot_mod as nt_nthroot_mod, totient as nt_totient,
    NumberTheoryError as CoreNumberTheoryError, QuadraticDirichlet as CoreQuadraticDirichlet,
};
// The buffer protocol is not in the stable ABI before 3.11, and PyO3 gates
// `pyo3::buffer` on exactly this cfg. The Python layer already falls back to
// `call_batch_raw` when these methods are absent (see `_dlpack._call_batch`),
// so a limited-API 3.10 build loses the bulk-copy fast path and nothing else.
#[cfg(any(not(Py_LIMITED_API), Py_3_11))]
use pyo3::buffer::PyBuffer;
use pyo3::conversion::FromPyObjectOwned;
use pyo3::exceptions::{PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyComplex, PyDict, PyFloat, PyInt, PyList, PyTuple};
use pyo3::IntoPyObjectExt;
use rug::{Integer, Rational};
use std::collections::BTreeMap;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
mod bigint;
mod boolean;
mod character;
mod coding;
mod fex;
mod ffield;
mod fpgroup;
mod lattice;
mod lean_tactic;
mod linprog;
mod matgroup;
mod mol;
mod pde;
mod pde_green_gaps;
mod pde_m3;
mod pde_m4;
mod pde_m5;
mod pde_m6;
mod pde_many_body;
mod pde_second_order;

// ---------------------------------------------------------------------------
// V1-3: Structured Python exception hierarchy
// ---------------------------------------------------------------------------

// V1-3: structured exception hierarchy.
// Base inherits from ValueError for backward compat with existing `except ValueError` tests.
mod energy_bounds;
mod funcfield;
mod joint_prob;
mod many_body;
mod noncommutative;
mod numfield;
mod orthopoly;
mod primitives;
mod specfun;
mod stabilizer;
mod tensor;
mod theta;
mod units;
mod verified_ode;
pyo3::create_exception!(alkahest, PyAlkahestError, pyo3::exceptions::PyValueError);
pyo3::create_exception!(alkahest, PyConversionError, PyAlkahestError);
pyo3::create_exception!(alkahest, PyDomainError, PyAlkahestError);
pyo3::create_exception!(alkahest, PyDiffError, PyAlkahestError);
pyo3::create_exception!(alkahest, PyPoolError, PyAlkahestError);
pyo3::create_exception!(alkahest, PyAssumptionError, PyAlkahestError);
pyo3::create_exception!(alkahest, PyDepthLimitError, PyAlkahestError);

fn depth_error_to_py(e: alkahest_core::DepthLimitError) -> PyErr {
    Python::attach(|py| {
        let exc_type = py.get_type::<PyDepthLimitError>();
        make_structured_err(py, &exc_type, &e)
    })
}

/// Refuse an expression too deeply nested to recurse over.
///
/// O(1) — the depth is cached on the pool node.  See
/// [`alkahest_core::kernel::depth`] for why every recursive consumer needs
/// this: without it a deep enough argument overflows the native stack, and a
/// stack overflow is a `SIGSEGV`, not an exception, so the caller's
/// `except Exception` never runs.
fn guard_depth(pool: &ExprPool, id: ExprId) -> PyResult<()> {
    alkahest_core::check_expr_depth(pool, id).map_err(depth_error_to_py)
}

/// [`guard_depth`] for every expression in `ids`: the first one past the
/// ceiling is refused.
fn guard_depth_all(pool: &ExprPool, ids: &[ExprId]) -> PyResult<()> {
    ids.iter().try_for_each(|&id| guard_depth(pool, id))
}

/// [`guard_depth`] for an expression still wrapped in its `PyExpr`.
fn guard_expr_depth(py: Python<'_>, expr: &PyExpr) -> PyResult<()> {
    guard_depth(&expr.pool.borrow(py).inner, expr.id)
}

/// [`guard_depth`] for the simplification entry points, which mostly do not
/// recurse.
///
/// The bottom-up traversals underneath `simplify` are stack-safe at any depth
/// — trampolined in `simplify::engine` and `simplify::parallel`, iterative in
/// `simplify::redex` — so charging them a 2 048-level ceiling refuses work
/// they can do. This refuses only the inputs that still reach a recursion:
/// see [`alkahest_core::check_simplify_depth`]. The error a caller sees is
/// identical to [`guard_depth`]'s, `E-DEPTH-001` and all.
///
/// O(1) at or under the ceiling; past it, one iterative walk.
fn guard_simplify_depth(pool: &ExprPool, id: ExprId) -> PyResult<()> {
    alkahest_core::check_simplify_depth(pool, id).map_err(depth_error_to_py)
}

/// Largest `n_pts` a plotting call will accept.
///
/// The renderers hand `n_pts` straight to `Vec::with_capacity`, so without a
/// ceiling a Python `int` becomes either a capacity-overflow panic or an
/// allocation the OOM killer resolves — neither of which a caller can catch.
/// 10 million points is already far past any useful SVG.
const MAX_PLOT_POINTS: usize = 10_000_000;

/// Largest series / Taylor-model order any entry point will accept.
///
/// Order sizes a coefficient vector, and Rust's allocator **aborts** on
/// failure — `SIGABRT`, no unwinding, nothing to catch.  `series(sin(x), x, 0,
/// 2**31 - 1)` did exactly that.  A truncation degree past this is not a
/// computation anyone is waiting for; 2^20 coefficients is already minutes of
/// exact-rational work.
const MAX_SERIES_ORDER: usize = 1 << 20;

/// Reject an order that would size an allocation out of the process.
fn checked_order(what: &str, order: usize) -> PyResult<usize> {
    if order > MAX_SERIES_ORDER {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "{what} must be at most {MAX_SERIES_ORDER} (got {order})"
        )));
    }
    Ok(order)
}

/// Largest floating-point precision, in bits, any entry point will accept.
///
/// `rug::Float::with_val` **panics** outside `[1, i32::MAX]`, and several
/// call sites double the precision internally, so the ceiling is set two
/// octaves below `i32::MAX` to leave room for that.  16 Mibit is ~5 million
/// decimal digits.
const MAX_PRECISION_BITS: u32 = 1 << 24;

/// Validate a user-supplied precision before it reaches `rug`.
///
/// `Float::with_val(0, x)` and `Float::with_val(huge, x)` both panic, and a
/// panic crossing PyO3 becomes `pyo3_runtime.PanicException`, which derives
/// from `BaseException` — so `except Exception` in a caller's loop does not
/// catch it and the loop dies.  Every entry point taking a `prec` /
/// `precision_bits` argument goes through here instead.
fn checked_prec(prec: u32) -> PyResult<u32> {
    if prec == 0 || prec > MAX_PRECISION_BITS {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "precision must be between 1 and {MAX_PRECISION_BITS} bits (got {prec})"
        )));
    }
    Ok(prec)
}

/// A Python ``int`` argument as `T`, or `Ok(None)` when it is an integer that
/// `T` cannot hold — negative for an unsigned `T`, or past `T::MAX`.
///
/// PyO3's own conversion raises `OverflowError` for both, which is not the
/// error any of these APIs documents: out-of-range values are a
/// `ValueError` (or an `IndexError`, or the subsystem's typed error) for the
/// in-range-but-invalid values right next to them, and a caller should not
/// have to catch two exception types for one mistake.  A non-integer is
/// still the `TypeError` PyO3 raises.
fn int_arg<'py, T: FromPyObjectOwned<'py>>(ob: &Bound<'py, PyAny>) -> PyResult<Option<T>> {
    match ob.extract::<T>().map_err(Into::<PyErr>::into) {
        Ok(v) => Ok(Some(v)),
        Err(e) if e.is_instance_of::<PyOverflowError>(ob.py()) => Ok(None),
        Err(e) => Err(e),
    }
}

/// [`int_arg`] for a count or limit: out of range is a `ValueError` naming
/// the argument.
fn nonneg_arg<'py, T: FromPyObjectOwned<'py>>(ob: &Bound<'py, PyAny>, name: &str) -> PyResult<T> {
    int_arg(ob)?.ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err(format!(
            "{name} must be a non-negative integer that fits in {} bits (got {ob})",
            std::mem::size_of::<T>() * 8
        ))
    })
}

/// A count or limit argument: a negative or oversized ``int`` is a
/// `ValueError` (see [`nonneg_arg`]), where a bare `usize` parameter raised
/// PyO3's `OverflowError`.
struct NonNeg<T>(T);

impl<'py, T: FromPyObjectOwned<'py>> FromPyObject<'_, 'py> for NonNeg<T> {
    type Error = PyErr;

    fn extract(ob: pyo3::Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        nonneg_arg(&ob, "argument").map(NonNeg)
    }
}

/// Parse a Python ``int`` (any size) into an interned integer expression.
fn integer_into_pool(pool: &ExprPool, n: &Bound<'_, PyAny>) -> PyResult<ExprId> {
    Ok(pool.integer(big_integer_from_py(n)?))
}

/// A Python int of any size as an exact `rug::Integer`.
///
/// `extract::<i64>()` first for the common case, then bytes (see
/// [`bigint::int_from_py`]) — never decimal text, which is quadratic and capped
/// at `sys.get_int_max_str_digits()` digits. `pool.integer` has accepted bignums
/// for a long time; `pool.rational` did not, and took `i64` directly —
/// so `pool.rational(math.factorial(30), 7)` raised `OverflowError: Python int
/// too large to convert to C long` while `pool.integer(math.factorial(30))` was
/// fine. Factorial- and binomial-scale numerators are ordinary in this domain,
/// and the kernel's `ExprPool::rational` already takes `impl Into<rug::Integer>`
/// — only the binding was narrow.
fn big_integer_from_py(n: &Bound<'_, PyAny>) -> PyResult<Integer> {
    if let Ok(v) = n.extract::<i64>() {
        return Ok(Integer::from(v));
    }
    if n.is_instance_of::<PyInt>() || n.hasattr("__index__")? {
        return bigint::int_from_py(n);
    }
    let s = n.str()?.to_string();
    Integer::parse(&s).map(Integer::from).map_err(|_| {
        PyOverflowError::new_err(format!("integer literal out of range or invalid: {s}"))
    })
}

/// A Python number as the most faithful pool node for it, or `None` when *ob* is
/// not a number this binding recognises (so callers can return
/// `NotImplemented` and let Python try the reflected operation).
///
/// This ladder exists because `extract::<f64>()` is **not** a test for "is a
/// float".  It goes through `__float__`, so it also swallows a Python `int` of
/// any size, a `fractions.Fraction`, a `decimal.Decimal` and every NumPy
/// scalar — and the arithmetic dunders used to take that arm first.  So
/// `x ** (10**30 + 1)` quietly became `x ** 1e30` (the `+ 1` gone, and an exact
/// integer power turned into a float one), and `x ** Fraction(1, 3)` became
/// `x ** 0.3333333333333333`, which is not a cube root and which nothing
/// downstream can recognise as one.  Neither loss was forced by the kernel:
/// `ExprPool::integer` and `ExprPool::rational` are `rug`-backed and unbounded,
/// so both values fit exactly.
///
/// Order matters:
///
/// 1. a real Python `float` (and `numpy.float64`, which subclasses it) *is* an
///    IEEE double, so a float node loses nothing — keep it;
/// 2. anything with `__index__` (`int`, `bool`, NumPy integer scalars) is an
///    exact integer, at whatever width;
/// 3. anything carrying integral `numerator`/`denominator` (`fractions.Fraction`,
///    any `numbers.Rational`) is an exact rational;
/// 4. anything whose `as_integer_ratio()` returns an integer pair
///    (`decimal.Decimal`) is an exact rational;
/// 5. only then `__float__`, for values that genuinely have no exact form to
///    offer — `numpy.float32`, `Decimal("NaN")`.
fn number_into_pool(pool: &ExprPool, ob: &Bound<'_, PyAny>) -> PyResult<Option<ExprId>> {
    if ob.is_instance_of::<PyFloat>() {
        return Ok(Some(pool.float(ob.extract::<f64>()?, 53)));
    }
    if ob.is_instance_of::<PyInt>() {
        return Ok(Some(integer_into_pool(pool, ob)?));
    }
    // NumPy integer scalars and anything else that is an integer by protocol.
    // The test is made on the *type*, so a `Fraction` or `Decimal` instance
    // doesn't pay for calling `__index__` and discarding the `TypeError`.
    // Not `pyo3::ffi::PyIndex_Check`: pyo3-ffi 0.21 bound it to the PyPy
    // symbol `PyPyIndex_Check`, so a CPython wheel built with it failed to
    // import on Linux (undefined symbol) and failed to link on Windows.
    if ob.get_type().hasattr("__index__")? {
        if let Ok(index) = ob.call_method0("__index__") {
            return Ok(Some(integer_into_pool(pool, &index)?));
        }
    }
    if let Some(id) = exact_ratio_into_pool(pool, ob)? {
        return Ok(Some(id));
    }
    if let Ok(x) = ob.extract::<f64>() {
        return Ok(Some(pool.float(x, 53)));
    }
    Ok(None)
}

/// Clone a `Py<T>` wherever this runs.
///
/// `Py<T>: Clone` has been behind PyO3's `py-clone` feature since 0.22, where it
/// panics on a thread that does not hold the GIL. Taking the GIL here instead
/// makes the `Clone` impls below safe to call from anywhere.
fn clone_py<T>(p: &Py<T>) -> Py<T> {
    Python::attach(|py| p.clone_ref(py))
}

/// [`clone_py`] through an `Option`.
fn clone_opt_py<T>(p: &Option<Py<T>>) -> Option<Py<T>> {
    p.as_ref().map(clone_py)
}

/// Convert to a Python object where there is no `PyResult` to return: every call
/// site's conversion is infallible barring allocation failure, which `IntoPy`
/// (this replaces it) also panicked on.
pub(crate) trait ToPyAny<'py>: IntoPyObject<'py> + Sized
where
    PyErr: From<Self::Error>,
{
    fn to_py_any(self, py: Python<'py>) -> Py<PyAny> {
        self.into_py_any(py)
            .expect("conversion to Python is infallible here")
    }
}

impl<'py, T> ToPyAny<'py> for T
where
    T: IntoPyObject<'py>,
    PyErr: From<T::Error>,
{
}

/// `PyList::new` for elements whose conversion to Python cannot fail (numbers and
/// existing Python objects), for the call sites with no `PyResult` to return.
pub(crate) fn pylist<'py, T, U>(
    py: Python<'py>,
    elements: impl IntoIterator<Item = T, IntoIter = U>,
) -> Bound<'py, PyList>
where
    T: IntoPyObject<'py>,
    U: ExactSizeIterator<Item = T>,
{
    PyList::new(py, elements).expect("element conversion to Python is infallible here")
}

/// [`pylist`], for tuples.
pub(crate) fn pytuple<'py, T, U>(
    py: Python<'py>,
    elements: impl IntoIterator<Item = T, IntoIter = U>,
) -> Bound<'py, PyTuple>
where
    T: IntoPyObject<'py>,
    U: ExactSizeIterator<Item = T>,
{
    PyTuple::new(py, elements).expect("element conversion to Python is infallible here")
}

// ---------------------------------------------------------------------------
// Default pool, and Python numbers / pool-free constants as operands
// ---------------------------------------------------------------------------

/// The process-wide default `ExprPool` (`alkahest.default_pool()`).
///
/// Used only when nothing else names a pool: `alkahest.sin(2)`,
/// `alkahest.Matrix([[1, 2], [3, 4]])`, `alkahest.pi` — calls whose arguments
/// are all Python numbers — outside any `alkahest.context(pool=...)` block.
/// An argument that *is* an `Expr` always decides the pool.
static DEFAULT_POOL: pyo3::sync::PyOnceLock<Py<PyExprPool>> = pyo3::sync::PyOnceLock::new();

fn default_pool_ref(py: Python<'_>) -> PyResult<&Py<PyExprPool>> {
    DEFAULT_POOL.get_or_try_init(py, || Py::new(py, PyExprPool::new()))
}

/// `alkahest.default_pool()` — the process-wide pool that pool-free calls use.
///
/// ``alkahest.sin(2)``, ``alkahest.Matrix([[1, 2], [3, 4]])`` and the module
/// constants ``alkahest.pi`` / ``E`` / ``I`` / ``oo`` have no ``Expr`` argument
/// to take a pool from. They use the pool of the innermost
/// ``alkahest.context(pool=...)`` block if one is open, and this pool
/// otherwise. It is created on first use and lives for the whole process.
///
/// A *closed* expression from this pool — one with no free symbols, such as
/// ``alkahest.pi / 2`` or ``alkahest.sqrt(2)`` — is a value rather than a
/// variable, so the arithmetic operators, the function constructors,
/// ``subs`` and ``Matrix`` copy it into the pool of the other operand:
/// ``x + alkahest.pi`` works for ``x`` from any pool. Expressions with free
/// symbols are never moved between pools (``E-POOL-001``).
#[pyfunction]
fn default_pool(py: Python<'_>) -> PyResult<Py<PyExprPool>> {
    Ok(default_pool_ref(py)?.clone_ref(py))
}

/// Private: `expr` in `pool` — itself if it already lives there, a copy if it
/// is a closed default-pool value (`alkahest.pi`, `alkahest.oo`), else `None`.
/// The Python wrappers use it for bounds and points (`integrate(f, x, 0, oo)`).
#[pyfunction]
#[pyo3(name = "_into_pool")]
fn py_into_pool(
    py: Python<'_>,
    expr: PyRef<PyExpr>,
    pool: Py<PyExprPool>,
) -> PyResult<Option<PyExpr>> {
    Ok(expr_into_pool(py, &expr, &pool)?.map(|id| PyExpr { id, pool }))
}

/// The pool a pool-free call uses: the innermost `alkahest.context(pool=...)`
/// pool, else [`DEFAULT_POOL`].
fn ambient_pool(py: Python<'_>) -> PyResult<Py<PyExprPool>> {
    if let Ok(ctx) = py.import("alkahest._context") {
        if let Ok(p) = ctx.getattr("active_pool").and_then(|f| f.call0()) {
            if let Ok(p) = p.extract::<Py<PyExprPool>>() {
                return Ok(p);
            }
        }
    }
    default_pool(py)
}

fn is_default_pool(py: Python<'_>, pool: &Py<PyExprPool>) -> bool {
    DEFAULT_POOL.get(py).is_some_and(|d| d.is(pool))
}

/// Symbol names the kernel reads as constants rather than variables.
/// `I` is one only in `Domain::Complex` (see `ExprPool::is_imaginary_unit`).
const RESERVED_CONSTANT_NAMES: [&str; 6] = [
    "pi",
    "EulerGamma",
    "Catalan",
    "Glaisher",
    "GoldenRatio",
    alkahest_core::kernel::pool::POS_INFINITY_SYMBOL,
];

fn is_reserved_constant_symbol(name: &str, domain: Domain) -> bool {
    RESERVED_CONSTANT_NAMES.contains(&name)
        || (name == ExprPool::IMAGINARY_UNIT_NAME && domain == Domain::Complex)
}

/// True when `id` has no free symbols: every symbol it reaches is a kernel
/// constant (`π`, `I`, `∞`, …). Binders (`RootSum`, quantifiers) count as
/// not closed — conservatively, since they carry a symbol of their own.
fn expr_is_closed(pool: &ExprPool, id: ExprId) -> bool {
    let mut stack = vec![id];
    let mut seen: std::collections::HashSet<ExprId> = std::collections::HashSet::new();
    while let Some(e) = stack.pop() {
        if !seen.insert(e) {
            continue;
        }
        let ok = pool.with(e, |d| match d {
            ExprData::Symbol { name, domain, .. } => is_reserved_constant_symbol(name, *domain),
            ExprData::Integer(_) | ExprData::Rational(_) | ExprData::Float(_) => true,
            ExprData::Add(a) | ExprData::Mul(a) => {
                stack.extend(a.iter().copied());
                true
            }
            ExprData::Func { args, .. } | ExprData::Predicate { args, .. } => {
                stack.extend(args.iter().copied());
                true
            }
            ExprData::Pow { base, exp } => {
                stack.push(*base);
                stack.push(*exp);
                true
            }
            ExprData::Piecewise { branches, default } => {
                for (c, v) in branches {
                    stack.push(*c);
                    stack.push(*v);
                }
                stack.push(*default);
                true
            }
            ExprData::BigO(a) => {
                stack.push(*a);
                true
            }
            _ => false,
        });
        if !ok {
            return false;
        }
    }
    true
}

/// `e` re-interned into `dst` when that is meaningful: `e` already lives
/// there, or it is a closed expression from the default pool (a value such as
/// `alkahest.pi`, which no pool owns). `None` otherwise — a genuine
/// cross-pool mix, which callers refuse with `E-POOL-001`.
fn expr_into_pool(py: Python<'_>, e: &PyExpr, dst: &Py<PyExprPool>) -> PyResult<Option<ExprId>> {
    if e.pool.is(dst) {
        return Ok(Some(e.id));
    }
    if !is_default_pool(py, &e.pool) {
        return Ok(None);
    }
    let bytes = {
        let src = e.pool.borrow(py);
        if !expr_is_closed(&src.inner, e.id) {
            return Ok(None);
        }
        alkahest_core::kernel::pool_persist::dag_to_bytes(&src.inner, &[e.id])
    };
    let dst = dst.borrow(py);
    let roots = alkahest_core::kernel::pool_persist::dag_from_bytes(&dst.inner, &bytes)
        .map_err(io_error_to_py)?;
    Ok(roots.first().copied())
}

/// True when `ob` is a Python number `number_into_pool` can coerce — tested
/// on the type, so a non-number never reaches the coercion ladder.
fn is_python_number(ob: &Bound<'_, PyAny>) -> bool {
    if ob.is_instance_of::<PyInt>() || ob.is_instance_of::<PyFloat>() {
        return true;
    }
    if ob.is_instance_of::<pyo3::types::PyString>() {
        return false;
    }
    let ty = ob.get_type();
    ty.hasattr("__index__").unwrap_or(false)
        || (ty.hasattr("numerator").unwrap_or(false) && ty.hasattr("denominator").unwrap_or(false))
        || is_decimal(ob).unwrap_or(false)
        || ty.hasattr("__float__").unwrap_or(false)
}

/// One operand of an operator or function constructor: an `Expr` (or the
/// `.value` of a `DerivedResult`), or a Python number not yet in any pool.
enum Operand<'py> {
    Expr(PyExpr),
    Number(Bound<'py, PyAny>),
}

/// Classify `ob`; `None` when it is neither an expression nor a number.
fn operand<'py>(ob: &Bound<'py, PyAny>) -> Option<Operand<'py>> {
    if let Ok(e) = ob.extract::<PyRef<PyExpr>>() {
        return Some(Operand::Expr(e.clone()));
    }
    if let Ok(dr) = ob.cast::<PyDerivedResult>() {
        return Some(Operand::Expr(dr.borrow().value.clone()));
    }
    if is_python_number(ob) {
        Some(Operand::Number(ob.clone()))
    } else {
        None
    }
}

/// Put `args` into one pool.
///
/// The pool is that of the first `Expr` that is not a default-pool constant,
/// else of the first `Expr`, else the ambient pool (context, then default).
/// Numbers are coerced exactly (`number_into_pool`), default-pool constants
/// are copied in, and an `Expr` from any other pool is `E-POOL-001`.
/// `Ok(None)` when some argument is not an expression or number at all.
fn unify_operands(
    py: Python<'_>,
    args: &[&Bound<'_, PyAny>],
) -> PyResult<Option<(Py<PyExprPool>, Vec<ExprId>)>> {
    let mut ops = Vec::with_capacity(args.len());
    for a in args {
        match operand(a) {
            Some(o) => ops.push(o),
            None => return Ok(None),
        }
    }
    unify_ops(py, &ops)
}

/// [`unify_operands`] on already-classified operands.
fn unify_ops(
    py: Python<'_>,
    ops: &[Operand<'_>],
) -> PyResult<Option<(Py<PyExprPool>, Vec<ExprId>)>> {
    // Common case first: every expression already shares one pool. Nothing
    // is moved, so no operand's closedness (a DAG walk) needs deciding.
    let mut pools = ops.iter().filter_map(|o| match o {
        Operand::Expr(e) => Some(&e.pool),
        Operand::Number(_) => None,
    });
    let target = match pools.next() {
        // Numbers only: the ambient pool.
        None => ambient_pool(py)?,
        Some(first) if pools.all(|p| p.is(first)) => first.clone_ref(py),
        // Mixed pools: the first expression that cannot move (anything but a
        // closed default-pool value) decides; the others must move into it.
        Some(first) => {
            let mut target = first.clone_ref(py);
            for o in ops {
                if let Operand::Expr(e) = o {
                    let movable = is_default_pool(py, &e.pool) && {
                        let p = e.pool.borrow(py);
                        expr_is_closed(&p.inner, e.id)
                    };
                    if !movable {
                        target = e.pool.clone_ref(py);
                        break;
                    }
                }
            }
            target
        }
    };
    let mut ids = Vec::with_capacity(ops.len());
    for o in ops {
        let id = match o {
            Operand::Expr(e) => expr_into_pool(py, e, &target)?.ok_or_else(pool_mismatch_err)?,
            Operand::Number(n) => {
                let pool = target.borrow(py);
                match number_into_pool(&pool.inner, n)? {
                    Some(id) => id,
                    None => return Ok(None),
                }
            }
        };
        ids.push(id);
    }
    Ok(Some((target, ids)))
}

/// [`unify_operands`] for a function constructor: an unrecognised argument is
/// a `TypeError` naming the function.
fn func_operands(
    py: Python<'_>,
    name: &str,
    args: &[&Bound<'_, PyAny>],
) -> PyResult<(Py<PyExprPool>, Vec<ExprId>)> {
    unify_operands(py, args)?.ok_or_else(|| {
        let bad = args
            .iter()
            .find(|a| operand(a).is_none())
            .and_then(|a| a.get_type().name().ok().map(|n| n.to_string()))
            .unwrap_or_else(|| "an unsupported value".to_string());
        PyTypeError::new_err(format!(
            "{name}() takes an Expr or a Python number (int, Fraction, float), got {bad}"
        ))
    })
}

/// True when *ob* is a `decimal.Decimal` (or a subclass of one).
fn is_decimal(ob: &Bound<'_, PyAny>) -> PyResult<bool> {
    // Cached: this runs on every `x + Fraction` / `x + Decimal` coercion, and
    // re-importing `decimal` each time was measurable.
    static DECIMAL: pyo3::sync::PyOnceLock<Py<PyAny>> = pyo3::sync::PyOnceLock::new();
    let py = ob.py();
    let cls = DECIMAL.get_or_try_init(py, || -> PyResult<Py<PyAny>> {
        Ok(py.import("decimal")?.getattr("Decimal")?.unbind())
    })?;
    ob.is_instance(cls.bind(py))
}

/// The exact value of *ob* as an integer or rational node, when it publishes one
/// through `numerator`/`denominator` or `as_integer_ratio()`.
///
/// Both halves must be honest Python `int`s.  A duck-typed `numerator` that is
/// itself a float is not a rational, and guessing at it would be the same
/// silent coercion this function exists to remove.
fn exact_ratio_into_pool(pool: &ExprPool, ob: &Bound<'_, PyAny>) -> PyResult<Option<ExprId>> {
    let pair = match (ob.getattr("numerator"), ob.getattr("denominator")) {
        (Ok(num), Ok(den)) => Some((num, den)),
        _ if is_decimal(ob)? => {
            // `Decimal` has no `numerator`, but `as_integer_ratio()` publishes
            // its exact value — and `Decimal("0.1")` really is one tenth, which
            // the float arm would have lost.  `Decimal("NaN").as_integer_ratio()`
            // raises; that value has no exact ratio, so fall through to the
            // float arm rather than failing.
            //
            // Deliberately keyed on `Decimal` rather than generalised to
            // "anything with `as_integer_ratio`": `numpy.float32` has one too,
            // and turning `np.float32(0.1)` into 13421773/134217728 while
            // Python's own `0.1` stays a float node would be a worse
            // inconsistency than the one this is fixing.
            match ob.call_method0("as_integer_ratio") {
                Ok(t) => t.extract::<(Bound<'_, PyAny>, Bound<'_, PyAny>)>().ok(),
                Err(_) => None,
            }
        }
        _ => None,
    };
    let Some((num, den)) = pair else {
        return Ok(None);
    };
    if !num.is_instance_of::<PyInt>() || !den.is_instance_of::<PyInt>() {
        return Ok(None);
    }
    let (num, den) = (big_integer_from_py(&num)?, big_integer_from_py(&den)?);
    if den == 0 {
        return Err(pyo3::exceptions::PyZeroDivisionError::new_err(
            "rational with a zero denominator",
        ));
    }
    // `pool.rational(2, 1)` interns a `Rational` node *distinct* from
    // `Integer(2)`, and every structural match on an integer exponent would
    // miss it.  Send whole values down the integer path so `x ** Fraction(4, 2)`
    // is the same node as `x ** 2`.
    let (num, den) = Rational::from((num, den)).into_numer_denom();
    if den == 1 {
        Ok(Some(pool.integer(num)))
    } else {
        Ok(Some(pool.rational(num, den)))
    }
}

fn pool_mismatch_err() -> PyErr {
    cross_pool_err(
        "[E-POOL-001] expressions belong to different ExprPool instances; combine only \
         symbols and values created from the same pool"
            .to_string(),
    )
}

// ---------------------------------------------------------------------------
// Cross-pool validation (E-POOL-001)
// ---------------------------------------------------------------------------
//
// An `ExprId` is an index into *one* pool.  An entry point that reads two
// expressions' ids against one pool without checking they share it silently
// reinterprets the foreign id as whatever node sits at that index — `diff(x*y,
// a_other)` differentiated by `y`, `q.add([x_from_p, y])` built `y + y`.  Every
// entry point that takes more than one pool-bound argument (or one plus a
// pool) runs `same_pool!` on all of them first.

/// The `PoolError` (`E-POOL-001`) for a cross-pool argument, with the
/// structured `code` / `remediation` attributes the other structured errors
/// carry.
fn cross_pool_err(message: String) -> PyErr {
    let err = PyPoolError::new_err(message);
    Python::attach(|py| {
        let v = err.value(py);
        v.setattr("code", "E-POOL-001").ok();
        v.setattr(
            "remediation",
            "build every argument from one ExprPool; an expression's id only has \
             meaning inside the pool that interned it",
        )
        .ok();
        v.setattr("span", py.None()).ok();
    });
    err
}

/// A value whose expressions are only meaningful inside one `ExprPool`.
trait PoolBound {
    /// Call `f` with the (Python object address of the) pool of every
    /// expression this value carries.
    fn for_each_pool(&self, f: &mut dyn FnMut(*mut pyo3::ffi::PyObject));
}

impl PoolBound for Py<PyExprPool> {
    fn for_each_pool(&self, f: &mut dyn FnMut(*mut pyo3::ffi::PyObject)) {
        f(self.as_ptr())
    }
}

impl PoolBound for PyRef<'_, PyExprPool> {
    fn for_each_pool(&self, f: &mut dyn FnMut(*mut pyo3::ffi::PyObject)) {
        f(self.as_ptr())
    }
}

impl PoolBound for PyExpr {
    fn for_each_pool(&self, f: &mut dyn FnMut(*mut pyo3::ffi::PyObject)) {
        f(self.pool.as_ptr())
    }
}

impl PoolBound for PyDerivedResult {
    fn for_each_pool(&self, f: &mut dyn FnMut(*mut pyo3::ffi::PyObject)) {
        self.value.for_each_pool(f)
    }
}

impl PoolBound for PyDistribution {
    fn for_each_pool(&self, f: &mut dyn FnMut(*mut pyo3::ffi::PyObject)) {
        self.pool.for_each_pool(f)
    }
}

impl PoolBound for PyDAE {
    fn for_each_pool(&self, f: &mut dyn FnMut(*mut pyo3::ffi::PyObject)) {
        self.pool.for_each_pool(f)
    }
}

impl PoolBound for PyODE {
    fn for_each_pool(&self, f: &mut dyn FnMut(*mut pyo3::ffi::PyObject)) {
        self.pool.for_each_pool(f)
    }
}

impl<T: PoolBound + pyo3::PyClass> PoolBound for PyRef<'_, T> {
    fn for_each_pool(&self, f: &mut dyn FnMut(*mut pyo3::ffi::PyObject)) {
        (**self).for_each_pool(f)
    }
}

impl<T: PoolBound + pyo3::PyClass> PoolBound for Py<T> {
    fn for_each_pool(&self, f: &mut dyn FnMut(*mut pyo3::ffi::PyObject)) {
        Python::attach(|py| self.borrow(py).for_each_pool(f))
    }
}

impl<T: PoolBound + ?Sized> PoolBound for &T {
    fn for_each_pool(&self, f: &mut dyn FnMut(*mut pyo3::ffi::PyObject)) {
        (**self).for_each_pool(f)
    }
}

impl<T: PoolBound> PoolBound for Option<T> {
    fn for_each_pool(&self, f: &mut dyn FnMut(*mut pyo3::ffi::PyObject)) {
        if let Some(t) = self {
            t.for_each_pool(f)
        }
    }
}

impl<T: PoolBound> PoolBound for [T] {
    fn for_each_pool(&self, f: &mut dyn FnMut(*mut pyo3::ffi::PyObject)) {
        for t in self {
            t.for_each_pool(f)
        }
    }
}

impl<T: PoolBound> PoolBound for Vec<T> {
    fn for_each_pool(&self, f: &mut dyn FnMut(*mut pyo3::ffi::PyObject)) {
        self.as_slice().for_each_pool(f)
    }
}

impl<A: PoolBound, B: PoolBound> PoolBound for (A, B) {
    fn for_each_pool(&self, f: &mut dyn FnMut(*mut pyo3::ffi::PyObject)) {
        self.0.for_each_pool(f);
        self.1.for_each_pool(f);
    }
}

/// A `(variable, lo, hi)` box entry.
impl<A: PoolBound> PoolBound for (A, f64, f64) {
    fn for_each_pool(&self, f: &mut dyn FnMut(*mut pyo3::ffi::PyObject)) {
        self.0.for_each_pool(f)
    }
}

/// Refuse (`E-POOL-001`) unless every pool-bound value in `args` lives in one
/// pool.  `args` pairs each value with the parameter name the error reports.
fn check_same_pool(op: &str, args: &[(&str, &dyn PoolBound)]) -> PyResult<()> {
    let mut first: Option<(&str, *mut pyo3::ffi::PyObject)> = None;
    let mut clash: Option<(&str, &str)> = None;
    for &(name, arg) in args {
        arg.for_each_pool(&mut |p| match first {
            None => first = Some((name, p)),
            Some((fname, fp)) if fp != p && clash.is_none() => clash = Some((fname, name)),
            Some(_) => {}
        });
        if let Some((a, b)) = clash {
            let a = pool_arg_label(a);
            let b = pool_arg_label(b);
            let what = if a == b {
                format!("the elements of {a} belong to different ExprPools")
            } else {
                format!("{b} belongs to a different ExprPool than {a}")
            };
            return Err(cross_pool_err(format!("[E-POOL-001] {op}(): {what}")));
        }
    }
    Ok(())
}

/// How [`check_same_pool`] names an argument: the parameter, or the receiver.
fn pool_arg_label(name: &str) -> String {
    match name {
        "slf" | "self" => "the pool it was called on".to_string(),
        n if n.starts_with("self.") || n.starts_with("slf.") => "the receiver".to_string(),
        n => format!("`{}`", n.trim_start_matches("r#")),
    }
}

/// `same_pool!("integrate"; expr, var)` — return `PoolError` (`E-POOL-001`)
/// from the enclosing function unless every listed argument lives in one
/// `ExprPool`.  Arguments may be `PyExpr`s, pools, `DerivedResult`s, the
/// pool-owning pyclasses, and `Vec`/`Option`/tuples of those.
macro_rules! same_pool {
    ($op:expr; $($arg:expr),+ $(,)?) => {
        check_same_pool($op, &[$((stringify!($arg), &$arg as &dyn PoolBound)),+])?
    };
}

/// Extract an `Expr` from `ob` and refuse (`E-POOL-001`) one from a pool other
/// than `pool` — for entry points that take expressions inside a `dict` or
/// `list` (bindings, input lists) rather than as typed arguments.
fn extract_expr_in<'py>(
    ob: &Bound<'py, PyAny>,
    pool: &Py<PyExprPool>,
    op: &str,
    what: &str,
) -> PyResult<PyRef<'py, PyExpr>> {
    let e: PyRef<'py, PyExpr> = ob.extract()?;
    if !e.pool.is(pool) {
        return Err(cross_pool_err(format!(
            "[E-POOL-001] {op}(): {what} belongs to a different ExprPool than the expression"
        )));
    }
    Ok(e)
}

/// True when *id* is a literal integer/rational/float zero.
/// `a + b` as the operators build it, folding the two cases a reader expects
/// to see folded the moment they are written:
///
/// * `a - a` (and `a + (-1)·a`) is `0` — not `(x + (x * -1))`, which every
///   consumer then had to rediscover. That unfolded zero is what made
///   `limit(sin(x)/(x - x), x, 0)` run past its budget instead of failing at
///   once, and `1/(x - x)` construct without complaint. Folded only when
///   `a − a = 0` really is an identity (see
///   [`alkahest_core::self_difference_is_zero`]: not for `∞`, `O(·)` or an
///   undefined `0⁻¹`).
/// * two exact rational literals add exactly: `R(1,3) + R(1,6)` is `1/2`,
///   not `(1/3 + 1/6)`.
///
/// Anything else is the plain `Add` node it always was.
fn build_sum(pool: &ExprPool, a: ExprId, b: ExprId) -> ExprId {
    let rat = |e: ExprId| {
        pool.with(e, |d| match d {
            ExprData::Integer(n) => Some(rug::Rational::from(&n.0)),
            ExprData::Rational(r) => Some(r.0.clone()),
            _ => None,
        })
    };
    if let (Some(p), Some(q)) = (rat(a), rat(b)) {
        let sum = p + q;
        return if *sum.denom() == 1 {
            pool.integer(sum.numer().clone())
        } else {
            let (n, d) = sum.into_numer_denom();
            pool.rational(n, d)
        };
    }
    let cancels = negated_term(pool, b) == Some(a) || negated_term(pool, a) == Some(b);
    if cancels && alkahest_core::self_difference_is_zero(a, pool) {
        return pool.integer(0_i32);
    }
    pool.add(vec![a, b])
}

/// `Some(t)` when `e` is `-1·t` (either factor order).
fn negated_term(pool: &ExprPool, e: ExprId) -> Option<ExprId> {
    pool.with(e, |d| match d {
        ExprData::Mul(f) if f.len() == 2 => {
            let is_m1 =
                |x: ExprId| pool.with(x, |d| matches!(d, ExprData::Integer(n) if n.0 == -1));
            if is_m1(f[0]) {
                Some(f[1])
            } else if is_m1(f[1]) {
                Some(f[0])
            } else {
                None
            }
        }
        _ => None,
    })
}

fn expr_is_literal_zero(pool: &ExprPool, id: ExprId) -> bool {
    match pool.get(id) {
        ExprData::Integer(n) => n.0.is_zero(),
        ExprData::Rational(r) => r.0.is_zero(),
        ExprData::Float(f) => f.inner == 0.0,
        _ => false,
    }
}

/// Coerce a substitution value (``Expr``, ``DerivedResult``, ``int``, or ``float``).
fn coerce_substituent(
    pool_py: &Py<PyExprPool>,
    ob: &Bound<'_, PyAny>,
    py: Python<'_>,
) -> PyResult<ExprId> {
    // A closed default-pool value (`alkahest.pi`) is copied in; anything else
    // from another pool is `E-POOL-001`.
    if let Ok(e) = ob.extract::<PyRef<PyExpr>>() {
        return expr_into_pool(py, &e, pool_py)?.ok_or_else(pool_mismatch_err);
    }
    if let Ok(dr) = ob.cast::<PyDerivedResult>() {
        let value = dr.borrow().value.clone();
        return expr_into_pool(py, &value, pool_py)?.ok_or_else(pool_mismatch_err);
    }
    let pool = pool_py.borrow(py);
    if let Some(id) = number_into_pool(&pool.inner, ob)? {
        return Ok(id);
    }
    integer_into_pool(&pool.inner, ob)
}

fn expr_is_zero(py: Python<'_>, expr: &PyExpr) -> bool {
    let pool = expr.pool.borrow(py);
    expr_is_literal_zero(&pool.inner, expr.id)
}

fn expr_ids_equal(a: &PyExpr, b: &PyExpr) -> bool {
    a.pool.is(&b.pool) && a.id == b.id
}
pyo3::create_exception!(alkahest, PyIntegrationError, PyAlkahestError);
pyo3::create_exception!(alkahest, PySeriesError, PyAlkahestError);
pyo3::create_exception!(alkahest, PyLimitError, PyAlkahestError);
pyo3::create_exception!(alkahest, PyMatrixError, PyAlkahestError);
pyo3::create_exception!(alkahest, PyEigenError, PyMatrixError);
pyo3::create_exception!(alkahest, PyLinearAlgebraError, PyMatrixError);
pyo3::create_exception!(alkahest, PyModularError, PyAlkahestError);
pyo3::create_exception!(alkahest, PyOdeError, PyAlkahestError);
pyo3::create_exception!(alkahest, PyDaeError, PyAlkahestError);
pyo3::create_exception!(alkahest, PyJitError, PyAlkahestError);
pyo3::create_exception!(alkahest, PySolverError, PyAlkahestError);
pyo3::create_exception!(alkahest, PyHomotopyError, PyAlkahestError);
pyo3::create_exception!(alkahest, PyCudaError, PyAlkahestError);
pyo3::create_exception!(alkahest, PyIoError, PyAlkahestError);
pyo3::create_exception!(alkahest, PyParseError, PyAlkahestError);
// V2-7 — Polynomial factorization
pyo3::create_exception!(alkahest, PyFactorError, PyAlkahestError);
// V2-2 — Resultants
pyo3::create_exception!(alkahest, PyResultantError, PyAlkahestError);
// V2-3 — Sparse interpolation
pyo3::create_exception!(alkahest, PySparseInterpError, PyAlkahestError);
pyo3::create_exception!(alkahest, PySparseGcdError, PyAlkahestError);
// V2-4 — Real root isolation
pyo3::create_exception!(alkahest, PyRealRootError, PyAlkahestError);
// V2-6 — LLL + integer relations
pyo3::create_exception!(alkahest, PyLatticeError, PyAlkahestError);
pyo3::create_exception!(alkahest, PyPslqError, PyAlkahestError);
pyo3::create_exception!(alkahest, PyCadError, PyAlkahestError);
// P1 item 9 — rigorous global bounds (Taylor models / validated numerics)
pyo3::create_exception!(alkahest, PyValidatedError, PyAlkahestError);
// P1 item 8 — positivity certificates (SOS / Positivstellensatz)
pyo3::create_exception!(alkahest, PySosError, PyAlkahestError);
pyo3::create_exception!(alkahest, PySumError, PyAlkahestError);
pyo3::create_exception!(alkahest, PyProductError, PyAlkahestError);
pyo3::create_exception!(alkahest, PyNumberTheoryError, PyAlkahestError);
pyo3::create_exception!(alkahest, PyLinearRecurrenceError, PyAlkahestError);
pyo3::create_exception!(alkahest, PyRsolveError, PyAlkahestError);
#[cfg(feature = "groebner")]
pyo3::create_exception!(alkahest, PyDiophantineError, PyAlkahestError);
// M9 — Gröbner bases over Q(params); E-PARAMGB-004 is a refusal, not a fault.
#[cfg(feature = "groebner")]
pyo3::create_exception!(alkahest, PyParamGroebnerError, PyAlkahestError);
// P1 search plumbing item 4 — budgets, cancellation, determinism
pyo3::create_exception!(alkahest, PyBudgetExceededError, PyAlkahestError);
// G10 — propositional layer (E-LOGIC-002…006): normal forms, minimisation, BDDs.
pyo3::create_exception!(alkahest, PyLogicError, PyAlkahestError);
// P1 item 7 — creative telescoping / holonomic (D-finite) machinery
pyo3::create_exception!(alkahest, PyHolonomicError, PyAlkahestError);
// Probability distributions and expectations (E-PROB-*).
pyo3::create_exception!(alkahest, PyProbabilityError, PyAlkahestError);
// Integral / sequence transforms (E-TRANSFORM-*). One class for the whole
// `transform` module, as `OdeError` is one class for the whole of E-ODE-*:
// the number says which table (00x Laplace, 01x Fourier, 10x Z) and whether the
// decline is a gap in the implementation or a refuted hypothesis.
pyo3::create_exception!(alkahest, PyTransformError, PyAlkahestError);
// Asymptotic expansions at infinity (E-ASYMPT-*).
pyo3::create_exception!(alkahest, PyAsymptoticError, PyAlkahestError);
// Formal power series (E-FPS-*).
pyo3::create_exception!(alkahest, PyFpsError, PyAlkahestError);

/// Build a structured exception with `.code`, `.remediation`, `.span` attributes.
fn make_structured_err<E: AlkahestErrorTrait>(
    _py: Python<'_>,
    exc_type: &pyo3::Bound<'_, pyo3::types::PyType>,
    e: &E,
) -> PyErr {
    let msg = e.to_string();
    let code = e.code();
    let remediation = e.remediation().unwrap_or("");
    // Prefix the stable code so `str(exc)` / logs are greppable without reading `.code`.
    let full_msg = if remediation.is_empty() {
        format!("[{code}] {msg}")
    } else {
        format!("[{code}] {msg}\nRemediation: {remediation}")
    };
    let exc = exc_type.call1((full_msg,)).unwrap();
    exc.setattr("code", code).ok();
    exc.setattr("remediation", e.remediation()).ok();
    exc.setattr("span", e.span()).ok();
    PyErr::from_value(exc)
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Parse a domain name. Accepts the wire spellings (`str(Domain.X)`, e.g.
/// `"nonneg"`), `"nonnegative"`, and the member names `repr(Domain.X)` prints
/// (`"NonNegative"`), all case-insensitively.
///
/// Anything else is a `ValueError`: an unknown name used to fall through to
/// `Domain::Real`, so a typo such as `"postive"` (or `"Complex"`) silently
/// produced a real symbol and changed every answer that depends on the sign
/// or the field.
fn parse_domain(s: &str) -> PyResult<Domain> {
    match s.to_ascii_lowercase().as_str() {
        "real" => Ok(Domain::Real),
        "complex" => Ok(Domain::Complex),
        "integer" => Ok(Domain::Integer),
        "positive" => Ok(Domain::Positive),
        "nonneg" | "nonnegative" => Ok(Domain::NonNegative),
        "nonzero" => Ok(Domain::NonZero),
        _ => Err(PyValueError::new_err(format!(
            "unknown domain {s:?}; expected one of 'real', 'complex', 'integer', \
             'positive', 'nonneg' (or 'nonnegative'), 'nonzero' (case-insensitive), \
             or an alkahest.Domain member"
        ))),
    }
}

/// Python-visible symbol domain (matches :class:`alkahest_core::kernel::Domain`).
#[pyclass(from_py_object, name = "Domain", eq, eq_int)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PyDomain {
    #[pyo3(name = "Real")]
    Real,
    #[pyo3(name = "Complex")]
    Complex,
    #[pyo3(name = "Integer")]
    Integer,
    #[pyo3(name = "Positive")]
    Positive,
    #[pyo3(name = "NonNegative")]
    NonNegative,
    #[pyo3(name = "NonZero")]
    NonZero,
}

#[pymethods]
impl PyDomain {
    fn __str__(&self) -> &'static str {
        self.wire_str()
    }

    fn __repr__(&self) -> String {
        format!("Domain.{self:?}")
    }

    /// Pickle support: a domain unpickles as the same member, by name.
    fn __reduce__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let helper = py.import("alkahest._pickle")?.getattr("_unpickle_domain")?;
        (helper, (format!("{self:?}"),)).into_py_any(py)
    }
}

impl PyDomain {
    const fn wire_str(self) -> &'static str {
        match self {
            PyDomain::Real => "real",
            PyDomain::Complex => "complex",
            PyDomain::Integer => "integer",
            PyDomain::Positive => "positive",
            PyDomain::NonNegative => "nonneg",
            PyDomain::NonZero => "nonzero",
        }
    }
}

impl From<PyDomain> for Domain {
    fn from(d: PyDomain) -> Self {
        match d {
            PyDomain::Real => Domain::Real,
            PyDomain::Complex => Domain::Complex,
            PyDomain::Integer => Domain::Integer,
            PyDomain::Positive => Domain::Positive,
            PyDomain::NonNegative => Domain::NonNegative,
            PyDomain::NonZero => Domain::NonZero,
        }
    }
}

impl From<Domain> for PyDomain {
    fn from(d: Domain) -> Self {
        match d {
            Domain::Real => PyDomain::Real,
            Domain::Complex => PyDomain::Complex,
            Domain::Integer => PyDomain::Integer,
            Domain::Positive => PyDomain::Positive,
            Domain::NonNegative => PyDomain::NonNegative,
            Domain::NonZero => PyDomain::NonZero,
        }
    }
}

fn parse_domain_arg(ob: Option<&Bound<'_, PyAny>>) -> PyResult<Domain> {
    let Some(ob) = ob else {
        return Ok(Domain::Real);
    };
    if ob.is_none() {
        return Ok(Domain::Real);
    }
    if let Ok(d) = ob.extract::<PyDomain>() {
        return Ok(d.into());
    }
    if let Ok(s) = ob.extract::<String>() {
        return parse_domain(&s);
    }
    Err(PyTypeError::new_err(
        "domain must be a str (e.g. 'real') or alkahest.Domain",
    ))
}

/// The domain set by the innermost ``alkahest.context(domain=...)`` frame, if any.
///
/// Read back out of the Python thread-local rather than mirrored in a Rust
/// thread-local on purpose: `alkahest._context` owns the context stack (it also
/// has `_overlay`, which pushes frames `context()` never sees), so a second copy
/// of the state here could silently disagree with what `active_domain()` reports.
/// Any failure to reach it — the pure-Python layer not importable, a
/// non-domain value in the frame — degrades to `None`, i.e. the historical
/// `Domain::Real` default. The exception is a frame whose domain *is* set but
/// does not parse (e.g. `context(domain="postive")`): that is a caller error
/// and is raised, rather than quietly producing a real symbol.
fn ambient_domain(py: Python<'_>) -> PyResult<Option<Domain>> {
    // Fast path. `pool.symbol` is a hot path — interning is measured directly
    // by `bench_codspeed.py::test_intern_symbol_cached` — and calling into
    // Python to ask for the ambient domain costs ~2 µs per symbol, which made
    // that benchmark 4.6x slower when this lookup was unconditional.
    //
    // `ACTIVE_CONTEXT_FRAMES` counts frames pushed by `alkahest._context`
    // across *all* threads, so it is deliberately conservative: it can say
    // "somebody, somewhere, has a context open" and send a thread that has no
    // context of its own down the slow path, but it can never report zero while
    // a frame is live. Zero therefore means no `context()` or `_overlay()`
    // block is open anywhere and the answer is `None` without touching Python.
    // The stack itself stays the single source of truth — this counts frames,
    // it does not mirror their contents.
    if ACTIVE_CONTEXT_FRAMES.load(Ordering::Acquire) == 0 {
        return Ok(None);
    }
    let Ok(module) = py.import("alkahest._context") else {
        return Ok(None);
    };
    let Ok(value) = module.call_method0("active_domain") else {
        return Ok(None);
    };
    if value.is_none() {
        return Ok(None);
    }
    parse_domain_arg(Some(&value)).map(Some)
}

/// Number of live `alkahest._context` frames, across every thread.
///
/// Maintained by `_note_context_push` / `_note_context_pop`, which
/// `alkahest._context` calls at the four places it mutates its stack (both
/// `context()` and `_overlay()`, each popping in a `finally`). Only ever read
/// as "is this zero", so an over-count costs a slow path and never a wrong
/// answer.
static ACTIVE_CONTEXT_FRAMES: AtomicUsize = AtomicUsize::new(0);

/// Record that `alkahest._context` pushed a frame. See [`ACTIVE_CONTEXT_FRAMES`].
#[pyfunction]
#[pyo3(name = "_note_context_push")]
fn py_note_context_push() {
    ACTIVE_CONTEXT_FRAMES.fetch_add(1, Ordering::Release);
}

/// Record that `alkahest._context` popped a frame. Saturates at zero so an
/// unbalanced pop cannot wrap the counter into a permanently non-zero state.
#[pyfunction]
#[pyo3(name = "_note_context_pop")]
fn py_note_context_pop() {
    // `fetch_update` is deprecated (renamed `try_update`) from Rust 1.99, but
    // `try_update` does not exist on the older toolchains still supported.
    #[allow(deprecated)]
    let _ = ACTIVE_CONTEXT_FRAMES.fetch_update(Ordering::Release, Ordering::Acquire, |n| {
        Some(n.saturating_sub(1))
    });
}

/// `parse_domain_arg`, but an absent/`None` argument falls back to the ambient
/// `alkahest.context(domain=...)` before falling back to [`Domain::Real`].
///
/// This is what makes `pool.symbol("x")` and `alkahest.symbol("x")` agree on the
/// sort inside a `context(domain=...)` block; they used to disagree, and the
/// disagreement was invisible until an SMT export declared `Real` where the
/// caller had asked for `Int`.
fn resolve_domain_arg(py: Python<'_>, ob: Option<&Bound<'_, PyAny>>) -> PyResult<Domain> {
    match ob.filter(|o| !o.is_none()) {
        Some(explicit) => parse_domain_arg(Some(explicit)),
        None => Ok(ambient_domain(py)?.unwrap_or(Domain::Real)),
    }
}

fn py_int_decimal(v: &Bound<'_, PyAny>) -> PyResult<String> {
    bigint::decimal_of(v)
}

fn diff_error_to_py(e: DiffError) -> PyErr {
    Python::attach(|py| {
        let exc_type = py.get_type::<PyDiffError>();
        make_structured_err(py, &exc_type, &e)
    })
}

fn assumption_error_to_py(e: AssumptionError) -> PyErr {
    Python::attach(|py| {
        let exc_type = py.get_type::<PyAssumptionError>();
        make_structured_err(py, &exc_type, &e)
    })
}

#[allow(dead_code)]
fn io_error_to_py(e: IoError) -> PyErr {
    Python::attach(|py| {
        let exc_type = py.get_type::<PyIoError>();
        make_structured_err(py, &exc_type, &e)
    })
}

fn integrate_error_to_py(e: IntegrationError) -> PyErr {
    // A budget/cancellation trip is not an integration failure — raise the
    // dedicated `BudgetExceededError` (E-BUDGET-*) instead of `IntegrationError`
    // so callers can catch it uniformly regardless of which engine tripped it.
    // (Budget trips are encoded inside `NotImplemented` for Rust semver; see
    // `IntegrationError::is_budget`.)
    if e.is_budget() {
        return Python::attach(|py| {
            let exc_type = py.get_type::<PyBudgetExceededError>();
            make_structured_err(py, &exc_type, &e)
        });
    }
    Python::attach(|py| {
        let exc_type = py.get_type::<PyIntegrationError>();
        make_structured_err(py, &exc_type, &e)
    })
}

// ---------------------------------------------------------------------------
// P1 search plumbing item 4 — budgets, cancellation, determinism
//
// `alkahest_core::budget::enter` returns an RAII guard that must be dropped
// on the same thread it was created on (the underlying stack is
// thread-local). `alkahest.context(budget=...)` is a `@contextmanager`, so
// its `push`/`pop` calls always run on the thread that entered the `with`
// block — there is no `push`/`pop` pair here without a matching thread, and
// no guard object crosses the Python/Rust boundary. Each `push_budget` call
// stores its guard on a Rust-side thread-local stack; `pop_budget` pops and
// drops the most recent one.
// ---------------------------------------------------------------------------

thread_local! {
    static PY_BUDGET_GUARDS: std::cell::RefCell<Vec<alkahest_core::budget::BudgetGuard>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Push a [`alkahest_core::budget::Budget`] onto this thread's active-budget
/// stack. Pair with [`py_pop_budget`]; `alkahest.context(budget=...)` calls
/// both around its `with` block.
#[pyfunction]
#[pyo3(name = "push_budget")]
#[pyo3(signature = (wall_ms=None, max_steps=None, seed=None, max_bytes=None))]
fn py_push_budget(
    wall_ms: Option<f64>,
    max_steps: Option<u64>,
    seed: Option<u64>,
    max_bytes: Option<u64>,
) -> PyResult<()> {
    let mut budget = alkahest_core::budget::Budget::new();
    if let Some(ms) = wall_ms {
        // `Duration::from_secs_f64` panics above `u64::MAX` seconds, and
        // `wall_ms=1e30` is a plausible way to spell "effectively unlimited".
        // Saturate at ~100 years instead of dying.
        if !ms.is_finite() || ms < 0.0 {
            return Err(PyValueError::new_err(
                "wall_ms must be a finite, non-negative number of milliseconds",
            ));
        }
        const MAX_WALL_SECS: f64 = 100.0 * 365.0 * 24.0 * 3600.0;
        let secs = (ms / 1000.0).min(MAX_WALL_SECS);
        budget.wall = Some(std::time::Duration::from_secs_f64(secs));
    }
    budget.max_steps = max_steps;
    budget.seed = seed;
    // `max_bytes` travels beside the budget rather than inside it: the Rust
    // `Budget` has only public fields and is not `#[non_exhaustive]`, so
    // growing it a field is a major semver break (see
    // `alkahest_core::budget::enter_with_memory`).
    let guard = alkahest_core::budget::enter_with_memory(budget, max_bytes);
    PY_BUDGET_GUARDS.with(|g| g.borrow_mut().push(guard));
    Ok(())
}

/// Pop the most recently pushed [`alkahest_core::budget::Budget`] from this
/// thread's active-budget stack, dropping its guard.
#[pyfunction]
#[pyo3(name = "pop_budget")]
fn py_pop_budget() -> PyResult<()> {
    let popped = PY_BUDGET_GUARDS.with(|g| g.borrow_mut().pop());
    if popped.is_none() {
        return Err(pyo3::exceptions::PyRuntimeError::new_err(
            "pop_budget() called with no active budget on this thread",
        ));
    }
    Ok(())
}

/// Cooperative budget checkpoint for loops written in Python (e.g.
/// `guess_holonomic`'s order/degree search): raise `BudgetExceededError` when
/// the active budget is spent (wall clock, steps, memory) or cancellation was
/// requested, otherwise return `None`. Private — `alkahest._check_budget`.
#[pyfunction]
#[pyo3(name = "check_budget")]
fn py_check_budget() -> PyResult<()> {
    alkahest_core::budget::check_all().map_err(budget_trip_into_py)
}

/// `True` if a [`alkahest_core::budget::Budget`] is active on this thread.
#[pyfunction]
#[pyo3(name = "is_budget_active")]
fn py_is_budget_active() -> bool {
    alkahest_core::budget::is_active()
}

// ---------------------------------------------------------------------------
// Ambient assumptions — same push/pop shape as the budget stack above.
//
// `Assumptions` is already threaded explicitly into `simplify` and `solve`,
// which are the calls a user makes directly. The engines that need a stated
// fact *indirectly* — `limit`, and therefore every improper integral that
// bottoms out in one — cannot be reached that way, so
// `alkahest.context(assumptions=…)` also installs the context on the Rust-side
// thread-local for the duration of its block.
//
// The guard records the pool's address, so the `Py<PyExprPool>` is retained
// alongside it: dropping the last reference to the pool while a frame naming
// it is live would leave the frame comparing against an address that could be
// reused. Nothing dereferences it either way, but keeping the pool alive makes
// the comparison mean what it says.
// ---------------------------------------------------------------------------

thread_local! {
    static PY_ASSUMPTION_GUARDS: std::cell::RefCell<
        Vec<(alkahest_core::simplify::AssumptionScope, Py<PyExprPool>)>,
    > = const { std::cell::RefCell::new(Vec::new()) };
}

/// Make `assumptions` visible to the Rust engines on this thread until
/// [`py_pop_assumptions`] is called. `alkahest.context(assumptions=…)` calls
/// both around its `with` block.
#[pyfunction]
#[pyo3(name = "push_assumptions")]
fn py_push_assumptions(py: Python<'_>, assumptions: PyRef<PyAssumptions>) -> PyResult<()> {
    let pool_obj = assumptions.pool.clone_ref(py);
    let guard = {
        let pool = assumptions.pool.borrow(py);
        alkahest_core::simplify::enter_assumptions(&assumptions.inner, &pool.inner)
    };
    PY_ASSUMPTION_GUARDS.with(|g| g.borrow_mut().push((guard, pool_obj)));
    Ok(())
}

/// Pop the most recently pushed ambient assumption frame on this thread.
#[pyfunction]
#[pyo3(name = "pop_assumptions")]
fn py_pop_assumptions() -> PyResult<()> {
    let popped = PY_ASSUMPTION_GUARDS.with(|g| g.borrow_mut().pop());
    if popped.is_none() {
        return Err(pyo3::exceptions::PyRuntimeError::new_err(
            "pop_assumptions() called with no active assumption scope on this thread",
        ));
    }
    Ok(())
}

/// The seed of the innermost active budget on this thread, or `None`.
#[pyfunction]
#[pyo3(name = "budget_seed")]
fn py_budget_seed() -> Option<u64> {
    alkahest_core::budget::seed()
}

/// Bytes of GMP (exact integer/rational) memory held live by the innermost
/// active budget frame — what `Budget(max_bytes=...)` is measured against.
///
/// Deliberately *not* in `alkahest.__all__`: it exists so a caller (and the
/// regression tests) can see what the ceiling is counting, not as a promise
/// about how exact arithmetic allocates.
#[pyfunction]
#[pyo3(name = "budget_bytes_used")]
fn py_budget_bytes_used() -> u64 {
    alkahest_core::budget::bytes_used()
}

/// Total bytes of GMP memory live in this process, or `0` when accounting is
/// not installed. See `py_budget_bytes_used`.
#[pyfunction]
#[pyo3(name = "gmp_live_bytes")]
fn py_gmp_live_bytes() -> u64 {
    alkahest_core::budget::gmp_live_bytes()
}

/// Request cancellation of the current cooperative operation(s), process-wide.
#[pyfunction]
#[pyo3(name = "request_cancel")]
fn py_request_cancel() {
    alkahest_core::budget::request_cancel();
}

/// Clear a previously requested cancellation.
#[pyfunction]
#[pyo3(name = "clear_cancel")]
fn py_clear_cancel() {
    alkahest_core::budget::clear_cancel();
}

/// `True` if [`py_request_cancel`] was called and not yet cleared.
#[pyfunction]
#[pyo3(name = "is_cancelled")]
fn py_is_cancelled() -> bool {
    alkahest_core::budget::is_cancelled()
}

fn series_error_to_py(e: SeriesError) -> PyErr {
    // The series engine reports "the requested order is out of reach" as
    // `InvalidOrder` (`SeriesError` is an exhaustive public enum, so it cannot
    // carry a `Truncated` variant without a major semver break) and records the
    // cause out of band. Recover it here so a work-ceiling trip raises
    // `E-SERIES-003` and a budget trip raises the same `BudgetExceededError`
    // (`E-BUDGET-*`) every other engine raises, instead of masquerading as
    // "you passed order 0".
    if matches!(e, SeriesError::InvalidOrder) {
        if let Some(r) = alkahest_core::calculus::series::take_series_refusal() {
            return Python::attach(|py| match r.budget() {
                Some(b) => {
                    let exc_type = py.get_type::<PyBudgetExceededError>();
                    make_structured_err(py, &exc_type, &b)
                }
                None => {
                    let exc_type = py.get_type::<PySeriesError>();
                    make_structured_err(py, &exc_type, &r)
                }
            });
        }
    }
    Python::attach(|py| {
        let exc_type = py.get_type::<PySeriesError>();
        make_structured_err(py, &exc_type, &e)
    })
}

/// Convert a `PrimaryDecompositionError` into a Python exception, recovering a
/// refusal recorded out of band.
///
/// `radical` and `primary_decomposition` report "I cannot certify this" as
/// `PrimaryDecompositionError::Factorization` (the enum is public and
/// exhaustive, so it cannot grow a `NotCertifiable` variant without a major
/// semver break) and record the real reason for `take_ideal_refusal`. Recover
/// it here so a refusal raises its own `E-IDEAL-005` / `E-IDEAL-006` instead of
/// an uncoded `ValueError` that autoresearch loops cannot branch on.
///
/// `PyAlkahestError` subclasses `ValueError`, so callers catching `ValueError`
/// are unaffected.
#[cfg(feature = "groebner")]
fn ideal_error_to_py(
    e: alkahest_core::ideal::PrimaryDecompositionError,
    mut side: SideChannel,
) -> PyErr {
    use alkahest_core::ideal::PrimaryDecompositionError;
    if matches!(e, PrimaryDecompositionError::Factorization(_)) {
        // A budget stop is carried the same way (see `ideal::radical`).
        if let Some(err) = Python::attach(|py| side.budget_err(py)) {
            return err;
        }
        if let Some(r) = side.ideal {
            return Python::attach(|py| {
                let exc_type = py.get_type::<PyAlkahestError>();
                make_structured_err(py, &exc_type, &r)
            });
        }
    }
    Python::attach(|py| {
        let exc_type = py.get_type::<PyAlkahestError>();
        make_structured_err(py, &exc_type, &e)
    })
}

fn limit_error_to_py(e: LimitError) -> PyErr {
    // The limit engine reports a budget/cancellation trip as `DepthExceeded`
    // (`LimitError` is an exhaustive public enum, so it cannot carry a
    // `Budget` variant without a major semver break) and records the cause
    // out-of-band. Recover it here so a budget trip raises the same
    // `BudgetExceededError` (`E-BUDGET-*`) every other engine raises, instead
    // of masquerading as "the limit is too hard".
    if matches!(e, LimitError::DepthExceeded) {
        if let Some(b) = alkahest_core::calculus::limits::last_budget_trip() {
            return Python::attach(|py| {
                let exc_type = py.get_type::<PyBudgetExceededError>();
                make_structured_err(py, &exc_type, &b)
            });
        }
    }
    // Same out-of-band channel, for the same semver reason: "no rule applies"
    // is true but useless when the missing rule is a fact only the caller can
    // supply. `E-LIMIT-006` names the parameter and what to assume about it.
    if matches!(e, LimitError::Unsupported) {
        if let Some(missing) = alkahest_core::calculus::limits::last_missing_assumption() {
            return Python::attach(|py| {
                let exc_type = py.get_type::<PyLimitError>();
                make_structured_err(py, &exc_type, &missing)
            });
        }
    }
    Python::attach(|py| {
        let exc_type = py.get_type::<PyLimitError>();
        make_structured_err(py, &exc_type, &e)
    })
}

fn parse_limit_direction(dir: Option<&str>) -> CoreLimitDirection {
    match dir.unwrap_or("+-").trim() {
        "+" => CoreLimitDirection::Plus,
        "-" => CoreLimitDirection::Minus,
        "+-" | "" => CoreLimitDirection::Bidirectional,
        _ => CoreLimitDirection::Bidirectional,
    }
}

/// Build a `DomainError` with `.code`/`.remediation` attributes for failures
/// that don't come from a type implementing `AlkahestError` (e.g.
/// [`alkahest_core::InterpEvalError`], which is intentionally lightweight
/// since it's an interpreter-internal detail, not a user-facing subsystem).
fn domain_error(py: Python<'_>, code: &str, message: String, remediation: &str) -> PyErr {
    coded_error::<PyDomainError>(py, code, message, remediation)
}

/// [`domain_error`] for any other exception class in the hierarchy.
///
/// Same shape as [`make_structured_err`] — `[CODE] message`, plus `.code`,
/// `.remediation` and `.span` attributes — for failures raised at the Python
/// boundary, where there is no Rust error type implementing `AlkahestError` to
/// hand it. The alternative is letting whatever PyO3 happened to produce
/// escape, which is how `residue` came to raise a bare `AttributeError`: not
/// an `AlkahestError`, so invisible to `except ak.AlkahestError`, and carrying
/// no code for a caller to branch on.
fn coded_error<E>(py: Python<'_>, code: &str, message: String, remediation: &str) -> PyErr
where
    E: pyo3::type_object::PyTypeInfo,
{
    let exc_type = py.get_type::<E>();
    let full_msg = format!("[{code}] {message}\nRemediation: {remediation}");
    let exc = exc_type.call1((full_msg,)).unwrap();
    exc.setattr("code", code).ok();
    exc.setattr("remediation", remediation).ok();
    exc.setattr("span", py.None()).ok();
    PyErr::from_value(exc)
}

/// Run `f`, turning a Rust panic inside it into a coded `AlkahestError`
/// (`E-INTERNAL-001`) instead of `pyo3_runtime.PanicException`.
///
/// PyO3 has no global panic hook, and a `PanicException` derives from
/// `BaseException`, so `except Exception` (and `except ak.AlkahestError`) in a
/// caller's loop does not catch it.  A panic is always a bug in alkahest, never
/// a property of the input; this boundary keeps it catchable and says so.
fn catch_internal_panic<T>(what: &str, f: impl FnOnce() -> PyResult<T>) -> PyResult<T> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(r) => r,
        Err(payload) => {
            let detail = payload
                .downcast_ref::<&str>()
                .map(|s| (*s).to_string())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "non-string panic payload".to_string());
            Err(Python::attach(|py| {
                coded_error::<PyAlkahestError>(
                    py,
                    "E-INTERNAL-001",
                    format!("internal error in {what}: {detail}"),
                    "this is a bug in alkahest, not a property of the input; please report it \
                     with a minimal example",
                )
            }))
        }
    }
}

/// A DAE refusal as the coded `DaeError` (still a `ValueError` subclass).
fn dae_error_to_py(e: alkahest_core::DaeStructureError) -> PyErr {
    Python::attach(|py| {
        let exc_type = py.get_type::<PyDaeError>();
        make_structured_err(py, &exc_type, &e)
    })
}

fn conv_error_to_py(e: alkahest_core::ConversionError) -> PyErr {
    Python::attach(|py| {
        let exc_type = py.get_type::<PyConversionError>();
        make_structured_err(py, &exc_type, &e)
    })
}

/// `cancel` / `together` errors: a budget trip inside the rational-function
/// arithmetic is reported as `ExponentTooLarge` (the Rust enum is exhaustive)
/// with the real cause in the budget's trip slot — raise that as
/// `BudgetExceededError`. Both bindings clear the slot before the call, so a trip
/// found here belongs to this call.
fn cancel_error_to_py(e: alkahest_core::ConversionError) -> PyErr {
    if matches!(e, alkahest_core::ConversionError::ExponentTooLarge) {
        if let Some(err) = Python::attach(budget_trip_to_py) {
            return err;
        }
    }
    conv_error_to_py(e)
}

fn factor_error_to_py(e: FactorError) -> PyErr {
    Python::attach(|py| {
        // A size refusal is reported as `FlintFailure` with its cause left in
        // the budget's trip slot; raise that as `BudgetExceededError`.
        if matches!(e, FactorError::FlintFailure) {
            if let Some(err) = budget_trip_to_py(py) {
                return err;
            }
        }
        let exc_type = py.get_type::<PyFactorError>();
        make_structured_err(py, &exc_type, &e)
    })
}

fn resultant_error_to_py(e: ResultantError) -> PyErr {
    Python::attach(|py| {
        let exc_type = py.get_type::<PyResultantError>();
        make_structured_err(py, &exc_type, &e)
    })
}

fn sparse_interp_error_to_py(e: SparseInterpError) -> PyErr {
    Python::attach(|py| {
        let exc_type = py.get_type::<PySparseInterpError>();
        make_structured_err(py, &exc_type, &e)
    })
}

fn sparse_gcd_error_to_py(e: SparseGcdError) -> PyErr {
    Python::attach(|py| {
        let exc_type = py.get_type::<PySparseGcdError>();
        make_structured_err(py, &exc_type, &e)
    })
}

fn real_root_error_to_py(e: RealRootError) -> PyErr {
    Python::attach(|py| {
        let exc_type = py.get_type::<PyRealRootError>();
        make_structured_err(py, &exc_type, &e)
    })
}

fn cad_error_to_py(e: CadError) -> PyErr {
    Python::attach(|py| {
        // `decide` reports a budget stop as `Unsupported` with the trip
        // recorded out of band (`CadError` is exhaustive).
        if matches!(e, CadError::Unsupported(m) if m.starts_with("stopped by the active budget")) {
            if let Some(err) = budget_trip_to_py(py) {
                return err;
            }
        }
        let exc_type = py.get_type::<PyCadError>();
        make_structured_err(py, &exc_type, &e)
    })
}

fn sum_error_to_py(e: SumError) -> PyErr {
    Python::attach(|py| {
        let exc_type = py.get_type::<PySumError>();
        make_structured_err(py, &exc_type, &e)
    })
}

fn product_error_to_py(e: ProductError) -> PyErr {
    Python::attach(|py| {
        let exc_type = py.get_type::<PyProductError>();
        make_structured_err(py, &exc_type, &e)
    })
}

fn number_theory_error_to_py(e: CoreNumberTheoryError) -> PyErr {
    Python::attach(|py| {
        let exc_type = py.get_type::<PyNumberTheoryError>();
        make_structured_err(py, &exc_type, &e)
    })
}

fn linear_recurrence_error_to_py(e: LinearRecurrenceError) -> PyErr {
    Python::attach(|py| {
        let exc_type = py.get_type::<PyLinearRecurrenceError>();
        make_structured_err(py, &exc_type, &e)
    })
}

fn rsolve_error_to_py(e: RsolveError) -> PyErr {
    Python::attach(|py| {
        let exc_type = py.get_type::<PyRsolveError>();
        make_structured_err(py, &exc_type, &e)
    })
}

/// `alkahest.pell_classes(d, n)` — every solution class of `x² − d·y² = n`.
///
/// `diophantine` reports one particular solution of a generalized Pell
/// equation, but `n` can have several fundamental solutions (inequivalent
/// under the unit group).  This returns all of them.
///
/// Args:
///     d: positive non-square integer.
///     n: nonzero integer.
///
/// Returns a ``dict`` with ``d``, ``n``, ``unit`` (the fundamental solution
/// ``(ux, uy)`` of ``x² − d·y² = 1``), ``negative_unit`` (fundamental solution
/// of ``x² − d·y² = −1`` or ``None``) and ``classes`` — a list of ``(x, y)``,
/// one per class, sorted by ``(y, x)``; empty when the equation has no
/// solution.  Every integer solution is
/// ``x + y√d = ±(x_c + y_c√d)·(ux + uy√d)^k`` for exactly one class ``c`` and
/// one ``k ∈ ℤ``.
///
/// Raises ``DiophantineError`` (``E-DIOPH-003``) for a square or
/// non-positive ``d``, ``n = 0``, or an instance whose complete search bound is
/// too large; ``BudgetExceededError`` when the active budget runs out.
///
/// Example::
///
///     pell_classes(10, 9)["classes"]   # [(3, 0), (7, 2), (13, 4)]
#[cfg(feature = "groebner")]
#[pyfunction]
#[pyo3(name = "pell_classes", signature = (d, n))]
fn py_pell_classes(
    py: Python<'_>,
    d: &Bound<'_, PyAny>,
    n: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let (dz, nz) = (big_integer_from_py(d)?, big_integer_from_py(n)?);
    let (pc, side) =
        core_call(|| py.detach(|| alkahest_core::solver::diophantine_pell_classes(&dz, &nz)));
    let pc = pc.map_err(|e| diophantine_error_to_py(e, side))?;
    let pair = |p: &(Integer, Integer)| -> PyResult<Py<PyAny>> {
        (bigint::int_to_py(py, &p.0)?, bigint::int_to_py(py, &p.1)?).into_py_any(py)
    };
    let out = pyo3::types::PyDict::new(py);
    out.set_item("d", bigint::int_to_py(py, &pc.d)?)?;
    out.set_item("n", bigint::int_to_py(py, &pc.n)?)?;
    out.set_item("unit", pair(&pc.unit)?)?;
    match &pc.negative_unit {
        Some(u) => out.set_item("negative_unit", pair(u)?)?,
        None => out.set_item("negative_unit", py.None())?,
    }
    let classes = pc.classes.iter().map(&pair).collect::<PyResult<Vec<_>>>()?;
    out.set_item("classes", classes)?;
    Ok(out.into())
}

#[cfg(feature = "groebner")]
fn diophantine_error_to_py(e: DiophantineError, side: SideChannel) -> PyErr {
    // `DiophantineError` is an exhaustive public enum, so a budget trip is
    // reported as `Unsupported` and its cause travels beside it.
    if matches!(e, DiophantineError::Unsupported(_)) {
        if let Some(b) = side.diophantine_trip {
            return Python::attach(|py| {
                let exc_type = py.get_type::<PyBudgetExceededError>();
                make_structured_err(py, &exc_type, &b)
            });
        }
    }
    Python::attach(|py| {
        let exc_type = py.get_type::<PyDiophantineError>();
        make_structured_err(py, &exc_type, &e)
    })
}

fn modular_error_to_py(e: ModularError) -> PyErr {
    Python::attach(|py| {
        let exc_type = py.get_type::<PyModularError>();
        make_structured_err(py, &exc_type, &e)
    })
}

fn lattice_error_to_py(e: LatticeError) -> PyErr {
    Python::attach(|py| {
        let exc_type = py.get_type::<PyLatticeError>();
        make_structured_err(py, &exc_type, &e)
    })
}

fn pslq_error_to_py(e: PslqError) -> PyErr {
    Python::attach(|py| {
        let exc_type = py.get_type::<PyPslqError>();
        make_structured_err(py, &exc_type, &e)
    })
}

// ---------------------------------------------------------------------------
// Out-of-band refusals and budget trips, handed to the converters by value
// ---------------------------------------------------------------------------

/// What one core call left in the out-of-band slots that refine its error.
///
/// Several core error enums are public and exhaustive, so a refusal that has no
/// variant of its own travels beside the error (a zero-test refusal behind
/// `MatrixError::SingularMatrix`, a budget trip behind `HolonomicError`'s "gave
/// up"). A converter that read those slots itself could not tell whether what
/// it found was recorded by *this* call or left behind by an earlier one.
/// [`core_call`] empties every slot before the call and takes them after it,
/// so a `SideChannel` holds this call's records and nothing else; converters
/// receive it by value and never touch the thread-locals.
#[derive(Default)]
struct SideChannel {
    trip: Option<alkahest_core::budget::BudgetTrip>,
    zero_test: Option<alkahest_core::matrix::ZeroTestRefusal>,
    spectrum: Option<alkahest_core::matrix::SpectrumRefusal>,
    matrix_exp: Option<alkahest_core::matrix::MatrixExpRefusal>,
    #[cfg(feature = "groebner")]
    ideal: Option<alkahest_core::ideal::IdealRefusal>,
    #[cfg(feature = "groebner")]
    diophantine_trip: Option<alkahest_core::budget::BudgetError>,
    #[cfg(feature = "groebner")]
    undefined_equation: Option<alkahest_core::solver::UndefinedEquation>,
    #[cfg(feature = "groebner")]
    triangularize: Option<alkahest_core::solver::regular_chains::TriangularizeRefusal>,
}

impl SideChannel {
    /// Take every slot (leaving them empty).
    fn take() -> Self {
        SideChannel {
            trip: alkahest_core::budget::take_trip(),
            zero_test: alkahest_core::matrix::take_zero_test_refusal(),
            spectrum: alkahest_core::matrix::take_spectrum_refusal(),
            matrix_exp: alkahest_core::matrix::take_matrix_exp_refusal(),
            #[cfg(feature = "groebner")]
            ideal: alkahest_core::ideal::take_ideal_refusal(),
            // Not consuming, but replaced by every `diophantine` call.
            #[cfg(feature = "groebner")]
            diophantine_trip: alkahest_core::solver::diophantine::last_budget_trip(),
            #[cfg(feature = "groebner")]
            undefined_equation: alkahest_core::solver::take_undefined_equation(),
            #[cfg(feature = "groebner")]
            triangularize: alkahest_core::solver::regular_chains::take_triangularize_refusal(),
        }
    }

    /// `BudgetExceededError` for this call's trip, if it recorded one.
    fn budget_err(&mut self, py: Python<'_>) -> Option<PyErr> {
        let trip = self.trip.take()?;
        let exc_type = py.get_type::<PyBudgetExceededError>();
        Some(make_structured_err(py, &exc_type, &trip))
    }
}

/// Run one core call with the out-of-band slots emptied first, and hand back
/// what it recorded in them.
fn core_call<T>(f: impl FnOnce() -> T) -> (T, SideChannel) {
    drop(SideChannel::take());
    let out = f();
    (out, SideChannel::take())
}

fn matrix_error_to_py(e: MatrixError, side: SideChannel) -> PyErr {
    // `SingularMatrix` covers two refusals: a determinant proven zero
    // (`E-MAT-003`) and one that could be proven neither way (`E-MAT-004`).
    // `MatrixError` is an exhaustive public enum, so the second cannot have its
    // own variant without a major semver break; it travels beside the error,
    // in this call's `SideChannel`.
    if matches!(e, MatrixError::SingularMatrix) {
        if let Some(r) = side.zero_test {
            return Python::attach(|py| {
                let exc_type = py.get_type::<PyMatrixError>();
                make_structured_err(py, &exc_type, &r)
            });
        }
    }
    Python::attach(|py| {
        let exc_type = py.get_type::<PyMatrixError>();
        make_structured_err(py, &exc_type, &e)
    })
}

/// A `MatrixError` from a call that has no out-of-band refusal (shape checks,
/// arithmetic): the variant means what it says.
fn plain_matrix_error(e: MatrixError) -> PyErr {
    matrix_error_to_py(e, SideChannel::default())
}

fn eigen_error_to_py(e: EigenError, side: SideChannel) -> PyErr {
    // `KernelComputationFailed` reaches Python from two places: the eigenvector
    // nullspace refused because one entry's vanishing is undecidable
    // (`E-LINALG-010` — fixable by substituting concrete parameters), or the
    // computed columns did not assemble (`E-EIGEN-006`). `EigenError` is an
    // exhaustive public enum, so the first travels out of band exactly as it
    // does for `nullspace`; see `linear_algebra_error_to_py`. The exception
    // class stays `EigenError` — only the code and the message get specific.
    if matches!(e, EigenError::KernelComputationFailed) {
        if let Some(r) = side.zero_test {
            return Python::attach(|py| {
                let exc_type = py.get_type::<PyEigenError>();
                make_structured_err(py, &exc_type, &r)
            });
        }
    }
    // `UnsupportedIrreducibleDegree` likewise covers two: a degree there is no
    // formula for (`E-EIGEN-004`), and a closed form that was produced and then
    // failed the `Π(z−λ) = det(zI−A)` check (`E-EIGEN-008`) — the radicals do
    // not describe the spectrum on the branches anything will read them on.
    if matches!(e, EigenError::UnsupportedIrreducibleDegree { .. }) {
        if let Some(r) = side.spectrum {
            return Python::attach(|py| {
                let exc_type = py.get_type::<PyEigenError>();
                make_structured_err(py, &exc_type, &r)
            });
        }
    }
    Python::attach(|py| {
        let exc_type = py.get_type::<PyEigenError>();
        make_structured_err(py, &exc_type, &e)
    })
}

thread_local! {
    /// Hypotheses recorded by the most recent `Matrix.matrix_exp` on this
    /// thread, rendered against the pool that call used.
    static MATRIX_EXP_SIDE_CONDITIONS: std::cell::RefCell<Vec<String>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Reset both ends of the side-condition channel at the start of a `matrix_exp`.
fn reset_matrix_exp_side_conditions() {
    let _ = alkahest_core::matrix::take_matrix_exp_side_conditions();
    MATRIX_EXP_SIDE_CONDITIONS.with(|c| c.borrow_mut().clear());
}

/// Render the hypotheses the core `matrix_exponential` just assumed, for
/// [`py_matrix_exp_side_conditions`].
fn capture_matrix_exp_side_conditions(pool: &alkahest_core::ExprPool) {
    let rendered: Vec<String> = alkahest_core::matrix::take_matrix_exp_side_conditions()
        .iter()
        .map(|c| c.display_with(pool).to_string())
        .collect();
    MATRIX_EXP_SIDE_CONDITIONS.with(|c| *c.borrow_mut() = rendered);
}

/// `alkahest.matrix_exp_side_conditions() -> list[str]`
///
/// The hypotheses the most recent :meth:`alkahest.Matrix.matrix_exp` on this
/// thread **assumed** in order to return the matrix it did — one string per
/// condition, e.g. ``"(a + (b · -1)) ≠ 0"``.
///
/// Two things land here: a difference of two eigenvalues that the expansion
/// divided by and could not prove non-zero, and — for a diagonalisable matrix
/// computed as ``P·e^D·P⁻¹`` — the determinant of a symbolic eigenvector
/// matrix ``P`` (``Matrix([[1,a],[0,2]]).matrix_exp()`` rests on ``a ≠ 0``).
/// ``Matrix([[a,1],[0,b]]).matrix_exp()`` has the off-diagonal
/// ``(e^a − e^b)/(a − b)``, which is ``e^A`` *for* ``a ≠ b``; at ``a = b`` the
/// matrix is defective and the entry is ``e^a``, the limit, not a quotient.
/// That generic-parameter reading is the one every CAS gives and is the useful
/// one — but a ``Matrix`` cannot carry the caveat, so it is reported beside the
/// result, as ``solve`` reports ``a ≠ 0`` through
/// :func:`alkahest.solve_side_conditions`.
///
/// An empty list means every gap divided by was *proven* non-zero, or that the
/// confluent branch was taken and nothing was divided by at all — not that
/// nothing was looked at. Reset by each ``matrix_exp`` call, so read it before
/// the next one; repeated reads of the same call agree.
#[pyfunction]
#[pyo3(name = "matrix_exp_side_conditions")]
fn py_matrix_exp_side_conditions() -> Vec<String> {
    MATRIX_EXP_SIDE_CONDITIONS.with(|c| c.borrow().clone())
}

thread_local! {
    /// Pivot hypotheses recorded by the most recent `Matrix.rank` / `rref` on
    /// this thread, rendered against the pool that call used.
    static MATRIX_RANK_SIDE_CONDITIONS: std::cell::RefCell<Vec<String>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// The hypotheses the most recent :meth:`alkahest.Matrix.rank` (or
/// :meth:`~alkahest.Matrix.rref`) on this thread rests on — one string per
/// pivot that is not a non-zero rational constant, e.g. ``"a ≠ 0"``.
///
/// For symbolic entries ``rank()`` is the **generic** rank: the rank over the
/// field of rational functions in the parameters. ``Matrix([[a]]).rank()`` is
/// ``1`` *for* ``a ≠ 0``; at ``a = 0`` it is ``0``. The returned rank is exact
/// wherever every listed condition holds and an upper bound everywhere (rank
/// can only drop under specialisation). The conditions are sufficient, not
/// necessary: where one fails, substitute the values and ask again.
///
/// An empty list means the elimination divided only by non-zero rational
/// constants, so the rank holds for every parameter value. Reset by each
/// ``rank`` / ``rref`` call.
#[pyfunction]
#[pyo3(name = "matrix_rank_side_conditions")]
fn py_matrix_rank_side_conditions() -> Vec<String> {
    MATRIX_RANK_SIDE_CONDITIONS.with(|c| c.borrow().clone())
}

/// Render and stash the core's rank hypotheses for `matrix_rank_side_conditions`.
fn capture_matrix_rank_side_conditions(pool: &alkahest_core::ExprPool) {
    let rendered: Vec<String> = alkahest_core::matrix::take_matrix_rank_side_conditions()
        .iter()
        .map(|c| c.display_with(pool).to_string())
        .collect();
    MATRIX_RANK_SIDE_CONDITIONS.with(|c| *c.borrow_mut() = rendered);
}

thread_local! {
    /// Hypotheses recorded by the most recent `Matrix.inverse` on this thread,
    /// rendered against the pool that call used.
    static MATRIX_INVERSE_SIDE_CONDITIONS: std::cell::RefCell<Vec<String>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// The hypotheses the most recent :meth:`alkahest.Matrix.inverse` on this
/// thread **assumed** in order to return the matrix it did — one string per
/// condition, e.g. ``"((a · d) + (b · c · -1)) ≠ 0"``.
///
/// Exactly one thing lands here: ``det(M) ≠ 0`` for a symbolic ``M``. The
/// determinant of ``[[a,b],[c,d]]`` is not the zero function, so ``adj/det``
/// is the inverse — *for the parameter values where ``ad − bc`` does not
/// vanish*. Whether a given set of values is on that locus is a question about
/// the parameters, not about the matrix, and only the caller can settle it.
///
/// An empty list means the determinant is a non-zero rational constant and the
/// hypothesis was **discharged**, not skipped. Reset by each ``inverse`` call,
/// so read it before the next one; repeated reads of the same call agree.
///
/// The condition is also present in the value — every entry carries a
/// ``det⁻¹`` factor, so evaluating on the singular locus raises rather than
/// returning a number — which is why this is an auditability channel rather
/// than the thing standing between the caller and a wrong answer.
#[pyfunction]
#[pyo3(name = "matrix_inverse_side_conditions")]
fn py_matrix_inverse_side_conditions() -> Vec<String> {
    MATRIX_INVERSE_SIDE_CONDITIONS.with(|c| c.borrow().clone())
}

fn linear_algebra_error_to_py(e: LinearAlgebraError, side: SideChannel) -> PyErr {
    // `UnsupportedField` covers three: "entries are not rational constants"
    // (`E-LINALG-007`), "a pivot could be proven neither zero nor non-zero"
    // (`E-LINALG-010`), and "`matrix_exp` will not stand behind this e^A"
    // (`E-LINALG-011`); see `matrix_error_to_py` for why none of the three has
    // a variant of its own. At most one channel answers `Some` — the
    // exponential's recorder clears the zero test's.
    if matches!(e, LinearAlgebraError::UnsupportedField) {
        if let Some(r) = side.matrix_exp {
            return Python::attach(|py| {
                let exc_type = py.get_type::<PyLinearAlgebraError>();
                make_structured_err(py, &exc_type, &r)
            });
        }
        if let Some(r) = side.zero_test {
            return Python::attach(|py| {
                let exc_type = py.get_type::<PyLinearAlgebraError>();
                make_structured_err(py, &exc_type, &r)
            });
        }
    }
    // `jordan_form`, `matrix_exp` and `diagonalize` all reach the spectrum
    // through `eigenvalues`, and `map_eigen_err` carries its
    // `UnsupportedIrreducibleDegree` across unchanged; so does the out-of-band
    // refusal behind it. See `eigen_error_to_py`.
    if matches!(e, LinearAlgebraError::UnsupportedIrreducibleDegree { .. }) {
        if let Some(r) = side.spectrum {
            return Python::attach(|py| {
                let exc_type = py.get_type::<PyLinearAlgebraError>();
                make_structured_err(py, &exc_type, &r)
            });
        }
    }
    Python::attach(|py| {
        let exc_type = py.get_type::<PyLinearAlgebraError>();
        make_structured_err(py, &exc_type, &e)
    })
}

fn ode_error_to_py(e: OdeError) -> PyErr {
    Python::attach(|py| {
        let exc_type = py.get_type::<PyOdeError>();
        make_structured_err(py, &exc_type, &e)
    })
}

// ---------------------------------------------------------------------------
// PyExprPool
// ---------------------------------------------------------------------------

/// The `ExprId`s of *args*, provided every one belongs to *pool*.
///
/// `pool.add` / `pool.mul` / `pool.func` used to read each argument's raw id
/// without looking at which pool it came from, so a foreign expression was
/// silently reinterpreted as whatever node sits at that index here.  The
/// operators already refuse that through `binary_operands`; the bulk
/// constructors now do too, with a stable code (`E-POOL-001`).
fn own_pool_ids(pool: &PyRef<'_, PyExprPool>, args: &[PyExpr], op: &str) -> PyResult<Vec<ExprId>> {
    let pool_ptr = pool.as_ptr();
    let mut ids = Vec::with_capacity(args.len());
    for (i, e) in args.iter().enumerate() {
        if e.pool.as_ptr() != pool_ptr {
            let py = pool.py();
            let err = PyPoolError::new_err(format!(
                "[E-POOL-001] pool.{op}(): argument {i} belongs to a different ExprPool"
            ));
            let v = err.value(py);
            v.setattr("code", "E-POOL-001").ok();
            v.setattr(
                "remediation",
                "build every argument from the pool the constructor is called on; \
                 an expression's id only has meaning inside the pool that interned it",
            )
            .ok();
            v.setattr("span", py.None()).ok();
            return Err(err);
        }
        ids.push(e.id);
    }
    Ok(ids)
}

// `weakref`: `alkahest._pickle` keeps a weak registry of pools by pickle
// token, so an expression unpickled in a process that still holds its pool
// lands back in that pool instead of a copy.
#[pyclass(name = "ExprPool", weakref)]
struct PyExprPool {
    inner: ExprPool,
}

#[pymethods]
impl PyExprPool {
    #[new]
    fn new() -> Self {
        PyExprPool {
            inner: ExprPool::new(),
        }
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __exit__(&self, _exc_type: Py<PyAny>, _exc_val: Py<PyAny>, _exc_tb: Py<PyAny>) -> bool {
        false
    }

    /// Free symbol. ``domain`` defaults to the ambient
    /// ``alkahest.context(domain=...)`` and only then to ``Domain.Real``.
    ///
    /// The fallback exists because the domain is not decoration: it picks the
    /// SMT-LIB sort (``Int`` vs ``Real``) and hence the logic (``QF_NIA`` vs
    /// ``QF_NRA``), so a pool symbol built inside a ``domain=Domain.Integer``
    /// block used to change the question being asked without changing any
    /// status a caller reads. Pass ``domain="real"`` explicitly to opt out.
    #[pyo3(signature = (name, domain=None, commutative=None))]
    fn symbol(
        slf: PyRef<'_, Self>,
        name: &str,
        domain: Option<&Bound<'_, PyAny>>,
        commutative: Option<bool>,
    ) -> PyResult<PyExpr> {
        let commutative = commutative.unwrap_or(true);
        let dom = resolve_domain_arg(slf.py(), domain)?;
        // `pi`, `EulerGamma`, `Catalan`, `Glaisher`, `GoldenRatio` (and `I`
        // in the complex domain) are how the kernel spells those constants,
        // so a variable with that name used to *be* the constant —
        // `simplify(sin(pool.symbol("pi")))` was `0`. A variable is a
        // variable: it is interned under a marked name that prints the same.
        // The constants are `pool.pi()`, `pool.euler_gamma()`, … and
        // `parse("pi")`.
        let id = if is_reserved_constant_symbol(name, dom) {
            let marked = format!("{name}{}", alkahest_core::kernel::USER_SYMBOL_MARKER);
            slf.inner.symbol_commutative(marked, dom, commutative)
        } else {
            slf.inner.symbol_commutative(name, dom, commutative)
        };
        let pool: Py<PyExprPool> = slf.into();
        Ok(PyExpr { id, pool })
    }

    /// The constant ``π`` (``parse("pi")``). ``pool.symbol("pi")`` is an
    /// ordinary variable that merely prints as ``pi``.
    fn pi(slf: PyRef<'_, Self>) -> PyExpr {
        let id = slf.inner.symbol("pi", Domain::Real);
        let pool: Py<PyExprPool> = slf.into();
        PyExpr { id, pool }
    }

    /// Euler's number ``e = exp(1)`` (``parse("E")``).
    #[pyo3(name = "E")]
    fn e_const(slf: PyRef<'_, Self>) -> PyExpr {
        let one = slf.inner.integer(1i32);
        let id = slf.inner.func("exp", vec![one]);
        let pool: Py<PyExprPool> = slf.into();
        PyExpr { id, pool }
    }

    /// The Euler–Mascheroni constant ``γ ≈ 0.5772`` (``parse("EulerGamma")``).
    fn euler_gamma(slf: PyRef<'_, Self>) -> PyExpr {
        let id = slf.inner.symbol("EulerGamma", Domain::Real);
        let pool: Py<PyExprPool> = slf.into();
        PyExpr { id, pool }
    }

    /// Catalan's constant ``G ≈ 0.9160`` (``parse("Catalan")``).
    fn catalan(slf: PyRef<'_, Self>) -> PyExpr {
        let id = slf.inner.symbol("Catalan", Domain::Real);
        let pool: Py<PyExprPool> = slf.into();
        PyExpr { id, pool }
    }

    /// The golden ratio ``φ = (1 + √5)/2`` (``parse("GoldenRatio")``).
    fn golden_ratio(slf: PyRef<'_, Self>) -> PyExpr {
        let id = slf.inner.symbol("GoldenRatio", Domain::Real);
        let pool: Py<PyExprPool> = slf.into();
        PyExpr { id, pool }
    }

    /// The Glaisher–Kinkelin constant ``A ≈ 1.2824`` (``parse("Glaisher")``).
    fn glaisher(slf: PyRef<'_, Self>) -> PyExpr {
        let id = slf.inner.symbol("Glaisher", Domain::Real);
        let pool: Py<PyExprPool> = slf.into();
        PyExpr { id, pool }
    }

    /// Canonical imaginary unit `I` (`Domain.Complex` symbol named ``"I"``).
    ///
    /// In ``evaluate(..., mode="complex")`` this auto-binds to ``1j`` when
    /// unbound. Symbolic simplification folds ``I**2 → -1``, etc.
    fn imaginary_unit(slf: PyRef<'_, Self>) -> PyExpr {
        let id = slf.inner.imaginary_unit();
        let pool: Py<PyExprPool> = slf.into();
        PyExpr { id, pool }
    }

    fn integer(slf: PyRef<'_, Self>, n: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        let id = integer_into_pool(&slf.inner, n)?;
        let pool: Py<PyExprPool> = slf.into();
        Ok(PyExpr { id, pool })
    }

    /// Exact rational `p/q`. Both take Python ints of any size, as
    /// [`integer`] does — see `big_integer_from_py`.
    fn rational(
        slf: PyRef<'_, Self>,
        p: &Bound<'_, PyAny>,
        q: &Bound<'_, PyAny>,
    ) -> PyResult<PyExpr> {
        let (num, den) = (big_integer_from_py(p)?, big_integer_from_py(q)?);
        if den == 0 {
            return Err(pyo3::exceptions::PyZeroDivisionError::new_err(
                "pool.rational(p, q) needs a non-zero denominator",
            ));
        }
        let id = slf.inner.rational(num, den);
        let pool: Py<PyExprPool> = slf.into();
        Ok(PyExpr { id, pool })
    }

    /// Apply a named primitive or symbolic function: ``pool.func("sin", [x])``, ``pool.func("f", [n])``.
    ///
    /// A built-in name at the wrong number of arguments (``pool.func("sqrt",
    /// [])``, ``pool.func("EllipticPi", [x])``) raises ``PoolError``
    /// (``E-POOL-002``); a name that is not built in takes any number.
    #[pyo3(name = "func")]
    fn apply_named(slf: PyRef<'_, Self>, name: &str, args: Vec<PyExpr>) -> PyResult<PyExpr> {
        let ids = own_pool_ids(&slf, &args, "func")?;
        let id = slf.inner.try_func(name, ids).map_err(|e| {
            let py = slf.py();
            let err = PyPoolError::new_err(format!("[E-POOL-002] pool.func(): {e}"));
            let v = err.value(py);
            v.setattr("code", "E-POOL-002").ok();
            v.setattr(
                "remediation",
                alkahest_core::errors::AlkahestError::remediation(&e).unwrap_or(""),
            )
            .ok();
            v.setattr("span", py.None()).ok();
            err
        })?;
        let pool: Py<PyExprPool> = slf.into();
        Ok(PyExpr { id, pool })
    }

    /// Private: the node the parsers build for the decimal float literal
    /// ``text`` — 53 bits for up to 17 significant digits, more for a longer
    /// literal, so a printed high-precision float reads back without being
    /// cut to an ``f64``.  ``None`` if ``text`` is not a float literal.
    fn _float_literal(slf: PyRef<'_, Self>, text: &str) -> Option<PyExpr> {
        let id = alkahest_core::parse::float_literal(&slf.inner, text)?;
        let pool: Py<PyExprPool> = slf.into();
        Some(PyExpr { id, pool })
    }

    /// The decimal integer literal `text` (ASCII digits, optional sign), for
    /// the Python parser.  Not `pool.integer(int(text))`: `int` refuses more
    /// than `sys.get_int_max_str_digits()` digits (4300 by default) with a
    /// `ValueError`, and `rug` reads any length in quasi-linear time.
    fn _integer_literal(slf: PyRef<'_, Self>, text: &str) -> PyResult<PyExpr> {
        let n: Integer = text.parse().map_err(|_| {
            pyo3::exceptions::PyValueError::new_err(format!("malformed integer literal: {text}"))
        })?;
        let id = slf.inner.integer(n);
        let pool: Py<PyExprPool> = slf.into();
        Ok(PyExpr { id, pool })
    }

    /// Build an addition node: ``pool.add([x, y, z])`` → `x + y + z`.
    ///
    /// Children are sorted canonically so ``pool.add([b, a]) == pool.add([a, b])``.
    ///
    /// This is the bulk path for a large sum: one call interns one node, so
    /// it is linear in ``len(args)``.  Accumulating with ``s = s + t`` (or the
    /// builtin ``sum()``) interns a new, one-wider ``Add`` at every step —
    /// quadratic in time and in pool memory, which the pool never gives back.
    ///
    /// Every argument must come from this pool; one from another pool raises
    /// ``PoolError`` (``E-POOL-001``).
    fn add(slf: PyRef<'_, Self>, args: Vec<PyExpr>) -> PyResult<PyExpr> {
        let ids = own_pool_ids(&slf, &args, "add")?;
        let id = slf.inner.add(ids);
        let pool: Py<PyExprPool> = slf.into();
        Ok(PyExpr { id, pool })
    }

    /// Build a multiplication node: ``pool.mul([x, y, z])`` → `x * y * z`.
    ///
    /// The bulk path for a large product, as ``add`` is for a sum.  Every
    /// argument must come from this pool (``PoolError``, ``E-POOL-001``).
    fn mul(slf: PyRef<'_, Self>, args: Vec<PyExpr>) -> PyResult<PyExpr> {
        let ids = own_pool_ids(&slf, &args, "mul")?;
        let id = slf.inner.mul(ids);
        let pool: Py<PyExprPool> = slf.into();
        Ok(PyExpr { id, pool })
    }

    #[pyo3(signature = (value, prec=None))]
    fn float(slf: PyRef<'_, Self>, value: f64, prec: Option<u32>) -> PyResult<PyExpr> {
        let prec = checked_prec(prec.unwrap_or(53))?;
        let id = slf.inner.float(value, prec);
        let pool: Py<PyExprPool> = slf.into();
        Ok(PyExpr { id, pool })
    }

    /// The node ``((f0 * f1) * f2) * ...`` — exactly what folding the factors
    /// with ``*`` interns — in one pass, without the ``n - 1`` intermediate
    /// products.  Private: the parser's bulk path for a ``*`` run.
    ///
    /// Plain ``mul(args)`` is not always that node.  ``mul`` sorts only when
    /// every factor commutes, so the fold sorts the commutative *prefix* at
    /// each step and stops sorting at the first non-commutative factor ``k``:
    /// ``0 * 8 * B`` (``B`` non-commutative) folds to ``Mul[8, 0, B]`` when
    /// ``8`` was interned first, where ``mul([0, 8, B])`` keeps ``[0, 8, B]``.
    /// The fold is therefore ``mul([mul(args[..k]), args[k..]...])``, which is
    /// what this builds; the inner product is the one intermediate the fold
    /// would also have interned.
    fn _mul_left_fold(slf: PyRef<'_, Self>, args: Vec<PyExpr>) -> PyResult<PyExpr> {
        let mut ids = own_pool_ids(&slf, &args, "_mul_left_fold")?;
        let pool_inner = &slf.inner;
        let k = ids
            .iter()
            .position(|&a| !alkahest_core::kernel::mult_tree_is_commutative(pool_inner, a))
            .unwrap_or(ids.len());
        let id = if k >= 2 && k < ids.len() {
            let prefix = pool_inner.mul(ids[..k].to_vec());
            ids.splice(..k, [prefix]);
            pool_inner.mul(ids)
        } else {
            pool_inner.mul(ids)
        };
        let pool: Py<PyExprPool> = slf.into();
        Ok(PyExpr { id, pool })
    }

    /// `O(arg)` — Landau remainder bound (V2-15 series API).
    fn big_o(slf: PyRef<'_, Self>, arg: PyExpr) -> PyResult<PyExpr> {
        same_pool!("pool.big_o"; slf, arg);
        let id = slf.inner.big_o(arg.id);
        let pool: Py<PyExprPool> = slf.into();
        Ok(PyExpr { id, pool })
    }

    /// Canonical `+∞` for ``limit(..., oo)`` (Unicode ∞, V2-16).
    fn pos_infinity(slf: PyRef<'_, Self>) -> PyExpr {
        let id = slf.inner.pos_infinity();
        let pool: Py<PyExprPool> = slf.into();
        PyExpr { id, pool }
    }

    /// Canonical `-∞` (`-1 · ∞`), the same expression as ``-pool.pos_infinity()``.
    fn neg_infinity(slf: PyRef<'_, Self>) -> PyExpr {
        let inf = slf.inner.pos_infinity();
        let id = slf.inner.mul(vec![slf.inner.integer(-1_i32), inf]);
        let pool: Py<PyExprPool> = slf.into();
        PyExpr { id, pool }
    }

    // PA-9 — Predicate constructors
    fn lt(slf: PyRef<'_, Self>, a: PyExpr, b: PyExpr) -> PyResult<PyExpr> {
        same_pool!("pool.lt"; slf, a, b);
        let id = slf.inner.pred_lt(a.id, b.id);
        let pool: Py<PyExprPool> = slf.into();
        Ok(PyExpr { id, pool })
    }
    fn le(slf: PyRef<'_, Self>, a: PyExpr, b: PyExpr) -> PyResult<PyExpr> {
        same_pool!("pool.le"; slf, a, b);
        let id = slf.inner.pred_le(a.id, b.id);
        let pool: Py<PyExprPool> = slf.into();
        Ok(PyExpr { id, pool })
    }
    fn gt(slf: PyRef<'_, Self>, a: PyExpr, b: PyExpr) -> PyResult<PyExpr> {
        same_pool!("pool.gt"; slf, a, b);
        let id = slf.inner.pred_gt(a.id, b.id);
        let pool: Py<PyExprPool> = slf.into();
        Ok(PyExpr { id, pool })
    }
    fn ge(slf: PyRef<'_, Self>, a: PyExpr, b: PyExpr) -> PyResult<PyExpr> {
        same_pool!("pool.ge"; slf, a, b);
        let id = slf.inner.pred_ge(a.id, b.id);
        let pool: Py<PyExprPool> = slf.into();
        Ok(PyExpr { id, pool })
    }
    fn pred_eq(slf: PyRef<'_, Self>, a: PyExpr, b: PyExpr) -> PyResult<PyExpr> {
        same_pool!("pool.pred_eq"; slf, a, b);
        let id = slf.inner.pred_eq(a.id, b.id);
        let pool: Py<PyExprPool> = slf.into();
        Ok(PyExpr { id, pool })
    }
    fn pred_ne(slf: PyRef<'_, Self>, a: PyExpr, b: PyExpr) -> PyResult<PyExpr> {
        same_pool!("pool.pred_ne"; slf, a, b);
        let id = slf.inner.pred_ne(a.id, b.id);
        let pool: Py<PyExprPool> = slf.into();
        Ok(PyExpr { id, pool })
    }
    fn pred_and(slf: PyRef<'_, Self>, args: Vec<PyExpr>) -> PyResult<PyExpr> {
        same_pool!("pool.pred_and"; slf, args);
        let ids: Vec<ExprId> = args.iter().map(|e| e.id).collect();
        let id = slf.inner.pred_and(ids);
        let pool: Py<PyExprPool> = slf.into();
        Ok(PyExpr { id, pool })
    }
    fn pred_or(slf: PyRef<'_, Self>, args: Vec<PyExpr>) -> PyResult<PyExpr> {
        same_pool!("pool.pred_or"; slf, args);
        let ids: Vec<ExprId> = args.iter().map(|e| e.id).collect();
        let id = slf.inner.pred_or(ids);
        let pool: Py<PyExprPool> = slf.into();
        Ok(PyExpr { id, pool })
    }
    fn pred_not(slf: PyRef<'_, Self>, a: PyExpr) -> PyResult<PyExpr> {
        same_pool!("pool.pred_not"; slf, a);
        let id = slf.inner.pred_not(a.id);
        let pool: Py<PyExprPool> = slf.into();
        Ok(PyExpr { id, pool })
    }
    fn pred_true(slf: PyRef<'_, Self>) -> PyExpr {
        let id = slf.inner.pred_true();
        let pool: Py<PyExprPool> = slf.into();
        PyExpr { id, pool }
    }
    fn pred_false(slf: PyRef<'_, Self>) -> PyExpr {
        let id = slf.inner.pred_false();
        let pool: Py<PyExprPool> = slf.into();
        PyExpr { id, pool }
    }

    /// Universal quantifier: ``∀ var . body`` (first-order logic).
    fn forall(slf: PyRef<'_, Self>, var: PyExpr, body: PyExpr) -> PyResult<PyExpr> {
        same_pool!("pool.forall"; slf, var, body);
        let id = slf.inner.forall(var.id, body.id);
        let pool: Py<PyExprPool> = slf.into();
        Ok(PyExpr { id, pool })
    }

    /// Existential quantifier: ``∃ var . body``.
    fn exists(slf: PyRef<'_, Self>, var: PyExpr, body: PyExpr) -> PyResult<PyExpr> {
        same_pool!("pool.exists"; slf, var, body);
        let id = slf.inner.exists(var.id, body.id);
        let pool: Py<PyExprPool> = slf.into();
        Ok(PyExpr { id, pool })
    }

    // V1-16: ExprPool persistence bindings
    /// Write the pool to `path` atomically (temp + rename).  Raises `IoError`
    /// on any filesystem failure.
    fn save_to(&self, path: &str) -> PyResult<()> {
        self.inner.checkpoint(path).map_err(io_error_to_py)
    }

    /// Pickle support — see `alkahest._pickle` for the semantics.  A pool
    /// pickles as a token naming it, not as its node table: unpickling
    /// yields the live pool with that token in this process if there is one
    /// (the original, or an earlier unpickled copy), otherwise a new pool
    /// that the expressions pickled with it are re-interned into.
    fn __reduce__(slf: &Bound<'_, Self>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let helper = py.import("alkahest._pickle")?.getattr("_reduce_pool")?;
        Ok(helper.call1((slf,))?.unbind())
    }

    /// Intern an expression serialised by `Expr.__reduce__` (the reachable
    /// DAG, see `pool_persist::dag_to_bytes`) into this pool.  Private: the
    /// unpickler's entry point.  Malformed bytes raise `IoError`.
    fn _expr_from_dag(slf: PyRef<'_, Self>, data: &[u8]) -> PyResult<PyExpr> {
        let roots = alkahest_core::kernel::pool_persist::dag_from_bytes(&slf.inner, data)
            .map_err(io_error_to_py)?;
        let [id] = roots[..] else {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "expected one pickled expression, found {}",
                roots.len()
            )));
        };
        let pool: Py<PyExprPool> = slf.into();
        Ok(PyExpr { id, pool })
    }

    /// Load a persisted pool from `path`.  Returns a new `ExprPool`.
    /// Raises `FileNotFoundError` if `path` does not exist, `IoError` for
    /// other failures.
    #[staticmethod]
    fn load_from(path: &str) -> PyResult<PyExprPool> {
        match load_from(path) {
            Ok(Some(inner)) => Ok(PyExprPool { inner }),
            Ok(None) => Err(pyo3::exceptions::PyFileNotFoundError::new_err(format!(
                "pool file not found: {path}"
            ))),
            Err(e) => Err(io_error_to_py(e)),
        }
    }
}

// ---------------------------------------------------------------------------
// PyExpr
// ---------------------------------------------------------------------------

#[pyclass(from_py_object, name = "Expr")]
struct PyExpr {
    id: alkahest_core::ExprId,
    pool: Py<PyExprPool>,
}

impl Clone for PyExpr {
    fn clone(&self) -> Self {
        Self {
            id: self.id,
            pool: clone_py(&self.pool),
        }
    }
}

/// Shared body of `Expr.node()` / `Expr._node_exact()`.
fn expr_node_impl(this: &PyExpr, py: Python<'_>, exact: bool) -> PyResult<Py<PyAny>> {
    let data = {
        let pool = this.pool.borrow(py);
        pool.inner.get(this.id)
    };

    macro_rules! wrap {
        ($id:expr) => {
            PyExpr {
                id: $id,
                pool: this.pool.clone_ref(py),
            }
            .to_py_any(py)
        };
    }

    macro_rules! ids_to_pylist {
        ($ids:expr) => {{
            let items: Vec<Py<PyAny>> = $ids.iter().map(|&id| wrap!(id)).collect();
            PyList::new(py, items)?.into_py_any(py)?
        }};
    }

    Ok(match data {
        alkahest_core::ExprData::Symbol { name, .. } => {
            PyList::new(py, vec!["symbol".into_py_any(py)?, name.into_py_any(py)?])?
                .into_py_any(py)?
        }
        alkahest_core::ExprData::Integer(n) => {
            let value = if exact {
                bigint::int_to_py(py, &n.0)?
            } else {
                n.0.to_string().into_py_any(py)?
            };
            PyList::new(py, vec!["integer".into_py_any(py)?, value])?.into_py_any(py)?
        }
        alkahest_core::ExprData::Rational(r) => {
            let (numer, denom) = if exact {
                (
                    bigint::int_to_py(py, r.0.numer())?,
                    bigint::int_to_py(py, r.0.denom())?,
                )
            } else {
                (
                    r.0.numer().to_string().into_py_any(py)?,
                    r.0.denom().to_string().into_py_any(py)?,
                )
            };
            PyList::new(py, vec!["rational".into_py_any(py)?, numer, denom])?.into_py_any(py)?
        }
        alkahest_core::ExprData::Float(f) => PyList::new(
            py,
            vec![
                "float".into_py_any(py)?,
                f.inner.to_string().into_py_any(py)?,
            ],
        )?
        .into_py_any(py)?,
        alkahest_core::ExprData::Add(args) => {
            PyList::new(py, vec!["add".into_py_any(py)?, ids_to_pylist!(args)])?.into_py_any(py)?
        }
        alkahest_core::ExprData::Mul(args) => {
            PyList::new(py, vec!["mul".into_py_any(py)?, ids_to_pylist!(args)])?.into_py_any(py)?
        }
        alkahest_core::ExprData::Pow { base, exp } => {
            PyList::new(py, vec!["pow".into_py_any(py)?, wrap!(base), wrap!(exp)])?
                .into_py_any(py)?
        }
        alkahest_core::ExprData::Func { name, args } => PyList::new(
            py,
            vec![
                "func".into_py_any(py)?,
                name.into_py_any(py)?,
                ids_to_pylist!(args),
            ],
        )?
        .into_py_any(py)?,
        alkahest_core::ExprData::Piecewise { branches, default } => {
            let br_items: Vec<Py<PyAny>> = branches
                .iter()
                .map(|&(cond, val)| crate::pytuple(py, vec![wrap!(cond), wrap!(val)]).to_py_any(py))
                .collect();
            PyList::new(
                py,
                vec![
                    "piecewise".into_py_any(py)?,
                    crate::pylist(py, br_items).into_py_any(py)?,
                    wrap!(default),
                ],
            )?
            .into_py_any(py)?
        }
        alkahest_core::ExprData::Predicate { kind, args } => {
            let kind_str = match kind {
                PredicateKind::Lt => "lt",
                PredicateKind::Le => "le",
                PredicateKind::Gt => "gt",
                PredicateKind::Ge => "ge",
                PredicateKind::Eq => "eq",
                PredicateKind::Ne => "ne",
                PredicateKind::And => "and",
                PredicateKind::Or => "or",
                PredicateKind::Not => "not",
                PredicateKind::True => "true",
                PredicateKind::False => "false",
            };
            PyList::new(
                py,
                vec![
                    "predicate".into_py_any(py)?,
                    kind_str.into_py_any(py)?,
                    ids_to_pylist!(args),
                ],
            )?
            .into_py_any(py)?
        }
        alkahest_core::ExprData::Forall { var, body } => {
            PyList::new(py, vec!["forall".into_py_any(py)?, wrap!(var), wrap!(body)])?
                .into_py_any(py)?
        }
        alkahest_core::ExprData::Exists { var, body } => {
            PyList::new(py, vec!["exists".into_py_any(py)?, wrap!(var), wrap!(body)])?
                .into_py_any(py)?
        }
        alkahest_core::ExprData::BigO(inner) => {
            PyList::new(py, vec!["big_o".into_py_any(py)?, wrap!(inner)])?.into_py_any(py)?
        }
        alkahest_core::ExprData::RootSum { poly, var, body } => PyList::new(
            py,
            vec![
                "root_sum".into_py_any(py)?,
                wrap!(poly),
                wrap!(var),
                wrap!(body),
            ],
        )?
        .into_py_any(py)?,
    })
}

#[pymethods]
impl PyExpr {
    // An `ExprId` is an index into *one* pool, so identity is the pair
    // (pool, id).  Comparing the id alone made `pool_p.symbol("x") ==
    // pool_q.symbol("zzz")` true whenever the two were interned at the same
    // index, and made such expressions collide as dict keys.
    //
    // The pool is identified by its Python object address — the same test
    // (`Py::is`) every cross-pool check in this module uses.  Every `PyExpr`
    // holds a strong reference to its pool, so the address cannot be reused
    // while an expression hashed with it is alive.
    fn __eq__(&self, other: PyRef<PyExpr>) -> bool {
        self.id == other.id && self.pool.is(&other.pool)
    }

    fn __hash__(&self) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.id.hash(&mut h);
        (self.pool.as_ptr() as usize).hash(&mut h);
        h.finish()
    }

    /// Pickle support: the expression's reachable DAG (not the whole pool)
    /// plus a reference to its pool object.
    ///
    /// The pool reference is what makes expressions pickled *together* share
    /// one pool after loading: `pickle` memoises the pool object, so it is
    /// reduced — and later rebuilt — once per pickle, and every expression
    /// in that pickle is re-interned into it.  How the pool itself is
    /// rebuilt is `ExprPool.__reduce__` (see `alkahest._pickle`).
    fn __reduce__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let bytes = {
            let pool = self.pool.borrow(py);
            alkahest_core::kernel::pool_persist::dag_to_bytes(&pool.inner, &[self.id])
        };
        let helper = py.import("alkahest._pickle")?.getattr("_reduce_expr")?;
        Ok(helper
            .call1((
                self.pool.clone_ref(py),
                pyo3::types::PyBytes::new(py, &bytes),
            ))?
            .unbind())
    }

    // Every renderer below walks the expression recursively, so each one is a
    // stack overflow — i.e. a `SIGSEGV`, not an exception — on a deep enough
    // tree.  `guard_depth` turns that into a catchable `DepthLimitError`.
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let pool = self.pool.borrow(py);
        guard_depth(&pool.inner, self.id)?;
        Ok(pool.inner.display(self.id).to_string())
    }

    fn __str__(&self, py: Python<'_>) -> PyResult<String> {
        let pool = self.pool.borrow(py);
        guard_depth(&pool.inner, self.id)?;
        Ok(pool.inner.display(self.id).to_string())
    }

    fn display_latex(&self, py: Python<'_>) -> PyResult<String> {
        let pool = self.pool.borrow(py);
        guard_depth(&pool.inner, self.id)?;
        Ok(alkahest_core::render_latex(self.id, &pool.inner))
    }

    fn display_unicode(&self, py: Python<'_>) -> PyResult<String> {
        let pool = self.pool.borrow(py);
        guard_depth(&pool.inner, self.id)?;
        Ok(alkahest_core::render_unicode(self.id, &pool.inner))
    }

    // ------------------------------------------------------------------
    // Arithmetic — accept Expr, int, or float on the right-hand side.
    // Return py.NotImplemented() for unrecognised types so Python can
    // try the reflected operation on the other operand.
    // ------------------------------------------------------------------

    fn __add__(&self, other: &Bound<'_, PyAny>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.binary_op(other, py, |p, a, b| Ok(build_sum(p, a, b)))
    }

    fn __radd__(&self, other: &Bound<'_, PyAny>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.binary_op(other, py, |p, a, b| Ok(build_sum(p, b, a)))
    }

    fn __sub__(&self, other: &Bound<'_, PyAny>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.binary_op(other, py, |p, a, b| {
            let neg_b = p.mul(vec![p.integer(-1i32), b]);
            Ok(build_sum(p, a, neg_b))
        })
    }

    fn __rsub__(&self, other: &Bound<'_, PyAny>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        // other - self
        self.binary_op(other, py, |p, a, b| {
            let neg_a = p.mul(vec![p.integer(-1i32), a]);
            Ok(build_sum(p, b, neg_a))
        })
    }

    fn __mul__(&self, other: &Bound<'_, PyAny>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.binary_op(other, py, |p, a, b| Ok(p.mul(vec![a, b])))
    }

    fn __rmul__(&self, other: &Bound<'_, PyAny>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.binary_op(other, py, |p, a, b| Ok(p.mul(vec![b, a])))
    }

    fn __truediv__(&self, other: &Bound<'_, PyAny>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.binary_op(other, py, |p, a, b| {
            if expr_is_literal_zero(p, b) {
                return Err(division_by_zero_error(py, "division by zero".to_string()));
            }
            let inv = p.pow(b, p.integer(-1i32));
            Ok(p.mul(vec![a, inv]))
        })
    }

    fn __rtruediv__(&self, other: &Bound<'_, PyAny>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        // other / self  =  other * self^-1
        self.binary_op(other, py, |p, a, b| {
            if expr_is_literal_zero(p, a) {
                return Err(division_by_zero_error(py, "division by zero".to_string()));
            }
            let inv_a = p.pow(a, p.integer(-1i32));
            Ok(p.mul(vec![b, inv_a]))
        })
    }

    fn __neg__(&self, py: Python<'_>) -> PyExpr {
        let pool = self.pool.borrow(py);
        let neg_one = pool.inner.integer(-1i32);
        let id = pool.inner.mul(vec![neg_one, self.id]);
        drop(pool);
        PyExpr {
            id,
            pool: self.pool.clone_ref(py),
        }
    }

    /// ``self ** exp`` — an ``Expr`` exponent, or a Python number coerced by
    /// `number_into_pool` (exactly, where the value has an exact form).
    ///
    /// This used to test `extract::<i64>()` then `extract::<f64>()` then
    /// `PyRef<PyExpr>`, which cost three separate answers:
    ///
    /// * `x ** (10**30 + 1)` became `x ** 1e30`, because a Python `int` wider
    ///   than `i64` still converts to `f64` — the `+ 1` was dropped in silence
    ///   and an exact integer power became a float one;
    /// * `x ** Fraction(1, 3)` became `x ** 0.3333333333333333`, a float power
    ///   rather than the cube root the caller wrote;
    /// * `x ** y` for a `y` from a *different* pool read `y`'s raw `ExprId` in
    ///   `x`'s pool, so `pool_a.symbol("x") ** pool_b.symbol("y")` returned
    ///   `x^x` instead of raising the pool-mismatch error every other operator
    ///   raises.
    ///
    /// Routing through `binary_op` — the same helper `__mul__` and friends
    /// use — settles all three.
    fn __pow__(
        &self,
        exp: &Bound<'_, PyAny>,
        modulo: Option<Py<PyAny>>,
        py: Python<'_>,
    ) -> PyResult<Py<PyAny>> {
        // `pow(expr, e, m)` used to discard `m` and return the unreduced power.
        // There is no modular exponentiation on a symbolic expression, so say so
        // rather than answer a question that was not asked.
        if modulo.map(|m| !m.is_none(py)).unwrap_or(false) {
            return Err(PyTypeError::new_err(
                "pow() with a modulus is not supported for Expr; reduce the result \
                 with a modular primitive instead of passing a third argument",
            ));
        }
        self.binary_op(exp, py, |p, a, b| Ok(p.pow(a, b)))
    }

    /// ``base ** self`` for a Python number ``base`` — ``2**x``, ``(-1)**k``.
    ///
    /// The base is coerced exactly, as every other reflected operator does:
    /// ``2**x`` is the integer ``2`` raised to ``x``, and ``0.5**x`` keeps
    /// its float base. ``Fraction(1, 2)**x`` has the exact base ``1/2`` on
    /// Python 3.12+, where ``Fraction.__pow__`` returns ``NotImplemented`` and
    /// this method receives the ``Fraction``. On 3.10/3.11 ``Fraction.__pow__``
    /// itself returns ``float(a) ** b``, so this method receives the float
    /// ``0.5`` and the base is that float; ``pool.rational(1, 2)**x`` is the
    /// spelling that is exact on every Python.
    fn __rpow__(
        &self,
        base: &Bound<'_, PyAny>,
        modulo: Option<Py<PyAny>>,
        py: Python<'_>,
    ) -> PyResult<Py<PyAny>> {
        if modulo.map(|m| !m.is_none(py)).unwrap_or(false) {
            return Err(PyTypeError::new_err(
                "pow() with a modulus is not supported for Expr",
            ));
        }
        self.binary_op(base, py, |p, a, b| Ok(p.pow(b, a)))
    }

    fn pow_expr(&self, exp: &PyExpr, py: Python<'_>) -> PyResult<PyExpr> {
        same_pool!("Expr.pow_expr"; self.pool, exp);
        let pool = self.pool.borrow(py);
        let id = pool.inner.pow(self.id, exp.id);
        drop(pool);
        Ok(PyExpr {
            id,
            pool: self.pool.clone_ref(py),
        })
    }

    /// The :class:`ExprPool` this expression lives in.
    ///
    /// Internal: pure-Python layers (e.g. :mod:`alkahest.controls`) that must
    /// mint auxiliary symbols in the caller's pool use this instead of asking
    /// for the pool as an extra argument.
    #[getter]
    fn _pool(&self, py: Python<'_>) -> Py<PyExprPool> {
        self.pool.clone_ref(py)
    }

    fn node_tag(&self, py: Python<'_>) -> String {
        let data = self.pool.borrow(py).inner.get(self.id);
        match data {
            alkahest_core::ExprData::Symbol { .. } => "symbol".to_string(),
            alkahest_core::ExprData::Integer(_) => "integer".to_string(),
            _ => "other".to_string(),
        }
    }

    // V2-20: expose expression tree structure for pure-Python pretty-printing.
    //
    // Returns a Python list [tag, arg...] describing this node:
    //   ["symbol",    name: str]
    //   ["integer",   value: str]
    //   ["rational",  numer: str, denom: str]
    //   ["float",     value: str]
    //   ["add",       [child: Expr, ...]]
    //   ["mul",       [child: Expr, ...]]
    //   ["pow",       base: Expr, exp: Expr]
    //   ["func",      name: str, [arg: Expr, ...]]
    //   ["piecewise", [[cond: Expr, val: Expr], ...], default: Expr]
    //   ["predicate", kind: str, [arg: Expr, ...]]
    fn node(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        expr_node_impl(self, py, false)
    }

    /// Like :meth:`node`, but ``"integer"`` and ``"rational"`` nodes carry
    /// Python ``int`` values instead of decimal strings.
    ///
    /// Internal: the pure-Python helpers use this instead of
    /// ``int(e.node()[1])``, which is quadratic in the digit count and raises
    /// ``ValueError`` past ``sys.get_int_max_str_digits()`` (4300 by default).
    /// ``node()`` keeps its string shape for compatibility.
    fn _node_exact(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        expr_node_impl(self, py, true)
    }
}

// Non-pymethod helpers for PyExpr.
impl PyExpr {
    /// `(pool, self, other)` in one pool, or `None` for an operand that is not
    /// an expression or a number (so the dunder can return `NotImplemented`).
    ///
    /// A number goes into `self`'s pool. An `Expr` from another pool is
    /// refused (`E-POOL-001`) unless one side is a closed default-pool value
    /// (`alkahest.pi`), which is copied into the other side's pool.
    fn binary_operands(
        &self,
        other: &Bound<'_, PyAny>,
        py: Python<'_>,
    ) -> PyResult<Option<(Py<PyExprPool>, ExprId, ExprId)>> {
        if let Ok(e) = other.extract::<PyRef<PyExpr>>() {
            if e.pool.is(&self.pool) {
                return Ok(Some((self.pool.clone_ref(py), self.id, e.id)));
            }
            let ops = [Operand::Expr(self.clone()), Operand::Expr(e.clone())];
            return Ok(unify_ops(py, &ops)?.map(|(p, ids)| (p, ids[0], ids[1])));
        }
        let pool = self.pool.borrow(py);
        Ok(number_into_pool(&pool.inner, other)?.map(|id| (self.pool.clone_ref(py), self.id, id)))
    }

    /// Apply `f(pool, self, other)` after [`Self::binary_operands`].
    fn binary_op(
        &self,
        other: &Bound<'_, PyAny>,
        py: Python<'_>,
        f: impl FnOnce(&ExprPool, ExprId, ExprId) -> PyResult<ExprId>,
    ) -> PyResult<Py<PyAny>> {
        match self.binary_operands(other, py)? {
            Some((pool_py, a, b)) => {
                let id = {
                    let pool = pool_py.borrow(py);
                    f(&pool.inner, a, b)?
                };
                Ok(PyExpr { id, pool: pool_py }.into_py_any(py)?)
            }
            None => Ok(py.NotImplemented()),
        }
    }
}

// ---------------------------------------------------------------------------
// V2-15 — Truncated series / Laurent + BigO
// ---------------------------------------------------------------------------

#[pyclass(from_py_object, name = "Series")]
#[derive(Clone)]
struct PySeries {
    expr: PyExpr,
}

#[pymethods]
impl PySeries {
    #[getter]
    fn expr(&self) -> PyExpr {
        self.expr.clone()
    }

    /// Pickle support: the expansion (with its `O(·)` term) as an `Expr`,
    /// which pickles in the pool scheme of `alkahest._pickle`.
    fn __reduce__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let helper = py.import("alkahest._pickle")?.getattr("_unpickle_series")?;
        (helper, (self.expr.clone().into_py_any(py)?,)).into_py_any(py)
    }

    /// Rebuild a series pickled by `__reduce__`. Private.
    #[staticmethod]
    fn _from_pickle(expr: PyExpr) -> PySeries {
        PySeries { expr }
    }

    /// The expansion with its trailing `O(·)` term dropped — SymPy's
    /// ``removeO()``.
    ///
    /// `Series.expr` keeps the `BigO` node, which is the honest thing for it to
    /// do (the remainder *is* part of the statement) and also what makes the
    /// result a dead end: `eval_expr`, `simplify` and `diff` all refuse a bare
    /// `O(x^n)`, so every caller re-implemented "walk the top-level sum and
    /// skip the `big_o` child" by hand — `tests/_tg_helpers.py` and
    /// `tests/silent_errors/corpus/` each carry a copy.
    ///
    /// What comes back is a **polynomial approximation, not the function**:
    /// dropping the remainder discards the only statement about the error, so
    /// it is the right input to `eval_expr` near the expansion point and the
    /// wrong thing to substitute back into an identity.
    fn truncated(&self, py: Python<'_>) -> PyExpr {
        let id = {
            let pool = self.expr.pool.borrow(py);
            let p = &pool.inner;
            match p.get(self.expr.id) {
                alkahest_core::kernel::ExprData::Add(terms) => {
                    let kept: Vec<_> = terms
                        .into_iter()
                        .filter(|&t| !matches!(p.get(t), alkahest_core::kernel::ExprData::BigO(_)))
                        .collect();
                    match kept.len() {
                        0 => p.integer(0_i32),
                        1 => kept[0],
                        _ => p.add(kept),
                    }
                }
                alkahest_core::kernel::ExprData::BigO(_) => p.integer(0_i32),
                _ => self.expr.id,
            }
        };
        PyExpr {
            id,
            pool: self.expr.pool.clone_ref(py),
        }
    }

    fn __repr__(&self, py: Python<'_>) -> String {
        let pool = self.expr.pool.borrow(py);
        format!("Series({})", pool.inner.display(self.expr.id))
    }

    fn __str__(&self, py: Python<'_>) -> String {
        let pool = self.expr.pool.borrow(py);
        pool.inner.display(self.expr.id).to_string()
    }
}

// ---------------------------------------------------------------------------
// PyFps — lazy formal power series over ℚ (experimental, PR #155)
// ---------------------------------------------------------------------------

/// Coerce a Python `int`, `fractions.Fraction`, or `(numer, denom)` tuple into a
/// rug `Rational`. (Floats are intentionally rejected — Fps is exact over ℚ.)
fn py_to_rational(ob: &Bound<'_, PyAny>) -> PyResult<Rational> {
    if let Ok(v) = ob.extract::<i64>() {
        return Ok(Rational::from(v));
    }
    if let Ok((n, d)) = ob.extract::<(i64, i64)>() {
        if d == 0 {
            return Err(pyo3::exceptions::PyZeroDivisionError::new_err(
                "Fps coefficient denominator is zero",
            ));
        }
        return Ok(Rational::from((Integer::from(n), Integer::from(d))));
    }
    // Fraction-like: has integer `numerator` / `denominator` attributes.
    if let (Ok(n), Ok(d)) = (ob.getattr("numerator"), ob.getattr("denominator")) {
        let nz = bigint::int_from_py(&n)
            .map_err(|_| PyTypeError::new_err("invalid numerator: expected an int"))?;
        let dz = bigint::int_from_py(&d)
            .map_err(|_| PyTypeError::new_err("invalid denominator: expected an int"))?;
        if dz == 0 {
            return Err(pyo3::exceptions::PyZeroDivisionError::new_err(
                "Fps coefficient denominator is zero",
            ));
        }
        return Ok(Rational::from((nz, dz)));
    }
    // Bare big integer.
    if ob.is_instance_of::<PyInt>() {
        return Ok(Rational::from(bigint::int_from_py(ob)?));
    }
    let s = ob.str()?.to_string();
    let z = Integer::parse(&s)
        .map_err(|_| PyTypeError::new_err(format!("cannot coerce {s} to a rational")))?;
    Ok(Rational::from(Integer::from(z)))
}

fn py_seq_to_rationals(seq: &Bound<'_, PyAny>) -> PyResult<Vec<Rational>> {
    let mut out = Vec::new();
    for item in seq.try_iter()? {
        out.push(py_to_rational(&item?)?);
    }
    Ok(out)
}

/// Lazy formal power series `∑ aₙ xⁿ` over ℚ with memoized coefficients
/// (experimental; mirrors the Rust :rust:`Fps`).
///
/// Exact-rational only — coefficients are Python `int` / `fractions.Fraction`.
/// Expression-backed series (`Fps.from_expr`) are snapshotted to a finite order
/// at construction (the Rust `Fps<'p>` borrows the pool, which cannot cross the
/// Python boundary), so coefficients past that order read as `0`; pass a larger
/// `order` for deeper work. All other constructors and operations are fully lazy
/// over `Fps<'static>`.
#[pyclass(from_py_object, name = "Fps", unsendable)]
#[derive(Clone)]
struct PyFps {
    inner: CoreFps<'static>,
}

#[pymethods]
impl PyFps {
    /// Series from explicit ascending rational coefficients of a polynomial.
    #[staticmethod]
    fn from_poly(coeffs: &Bound<'_, PyAny>) -> PyResult<Self> {
        let cs = py_seq_to_rationals(coeffs)?;
        Ok(PyFps {
            inner: CoreFps::from_poly(&cs),
        })
    }

    /// Series of `p(x)/q(x)` from ascending coefficient lists `num` / `den`
    /// (requires `den[0] != 0`).
    #[staticmethod]
    fn from_rational(num: &Bound<'_, PyAny>, den: &Bound<'_, PyAny>) -> PyResult<Self> {
        let n = py_seq_to_rationals(num)?;
        let d = py_seq_to_rationals(den)?;
        Ok(PyFps {
            inner: CoreFps::from_rational(&n, &d).map_err(fps_error_to_py)?,
        })
    }

    /// Snapshot the series of `expr` in `var` about `0` to `order` coefficients.
    ///
    /// Coefficients of index `>= order` read as `0` (see the class note).
    #[staticmethod]
    #[pyo3(signature = (expr, var, order=32))]
    fn from_expr(
        py: Python<'_>,
        expr: PyRef<PyExpr>,
        var: PyRef<PyExpr>,
        order: usize,
    ) -> PyResult<Self> {
        same_pool!("Fps.from_expr"; expr, var);
        let order = checked_order("Fps order", order)?;
        let pool = expr.pool.borrow(py);
        guard_depth(&pool.inner, expr.id)?;
        let fps = CoreFps::from_expr(expr.id, var.id, &pool.inner).map_err(fps_error_to_py)?;
        let coeffs = fps.coeffs(order);
        Ok(PyFps {
            inner: CoreFps::from_poly(&coeffs),
        })
    }

    /// The zero series.
    #[staticmethod]
    fn zero() -> Self {
        PyFps {
            inner: CoreFps::zero(),
        }
    }

    /// The constant series `c`.
    #[staticmethod]
    fn constant(c: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(PyFps {
            inner: CoreFps::constant(py_to_rational(c)?),
        })
    }

    /// The series `x`.
    #[staticmethod]
    fn x() -> Self {
        PyFps {
            inner: CoreFps::x(),
        }
    }

    /// `exp(x) = ∑ xⁿ/n!`.
    #[staticmethod]
    fn exp_series() -> Self {
        PyFps {
            inner: CoreFps::exp_series(),
        }
    }

    /// `sin(x) = ∑ (−1)ᵏ x^{2k+1}/(2k+1)!`.
    #[staticmethod]
    fn sin_series() -> Self {
        PyFps {
            inner: CoreFps::sin_series(),
        }
    }

    /// `cos(x) = ∑ (−1)ᵏ x^{2k}/(2k)!`.
    #[staticmethod]
    fn cos_series() -> Self {
        PyFps {
            inner: CoreFps::cos_series(),
        }
    }

    /// `log(1+x) = ∑_{n≥1} (−1)^{n+1} xⁿ/n`.
    #[staticmethod]
    fn log1p_series() -> Self {
        PyFps {
            inner: CoreFps::log1p_series(),
        }
    }

    /// `atan(x) = ∑_{k≥0} (−1)ᵏ x^{2k+1}/(2k+1)`.
    #[staticmethod]
    fn atan_series() -> Self {
        PyFps {
            inner: CoreFps::atan_series(),
        }
    }

    /// Binomial series `(1+x)^α = ∑ C(α,n) xⁿ` for rational `α`.
    #[staticmethod]
    fn binomial_series(alpha: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(PyFps {
            inner: CoreFps::binomial_series(py_to_rational(alpha)?),
        })
    }

    /// The `n`-th coefficient `aₙ` as a Python `int` / `Fraction`.
    fn coeff(&self, py: Python<'_>, n: usize) -> PyResult<Py<PyAny>> {
        // The memoising probe behind `coeff` sizes a coefficient vector from
        // `n`; an unchecked Python int aborts the process in the allocator.
        let n = checked_order("Fps coefficient index", n)?;
        rational_to_py(py, &self.inner.coeff(n))
    }

    /// The first `n` coefficients `[a₀, …, a_{n-1}]`.
    fn coeffs(&self, py: Python<'_>, n: usize) -> PyResult<Py<PyAny>> {
        let n = checked_order("Fps coefficient count", n)?;
        let out = PyList::empty(py);
        for c in self.inner.coeffs(n) {
            out.append(rational_to_py(py, &c)?)?;
        }
        out.into_py_any(py)
    }

    /// Truncate to a symbolic `Expr` of degree `< order` in `var` (with an
    /// `O(varᵒʳᵈᵉʳ)` tail).
    fn to_expr(&self, py: Python<'_>, var: PyRef<PyExpr>, order: u32) -> PyResult<PyExpr> {
        checked_order("Fps order", order as usize)?;
        let pool_py = var.pool.clone_ref(py);
        let id = {
            let pool = pool_py.borrow(py);
            self.inner.to_expr(var.id, order, &pool.inner)
        };
        Ok(PyExpr { id, pool: pool_py })
    }

    /// Sum `self + other`.
    fn add(&self, other: &PyFps) -> Self {
        PyFps {
            inner: self.inner.add(&other.inner),
        }
    }

    /// Difference `self - other`.
    fn sub(&self, other: &PyFps) -> Self {
        PyFps {
            inner: self.inner.sub(&other.inner),
        }
    }

    /// Cauchy product `self * other`.
    fn mul(&self, other: &PyFps) -> Self {
        PyFps {
            inner: self.inner.mul(&other.inner),
        }
    }

    /// Scale every coefficient by the rational `c`.
    fn scale(&self, c: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(PyFps {
            inner: self.inner.scale(py_to_rational(c)?),
        })
    }

    /// Quotient `self / other` (requires `other(0) != 0`).
    fn div(&self, other: &PyFps) -> PyResult<Self> {
        Ok(PyFps {
            inner: self.inner.div(&other.inner).map_err(fps_error_to_py)?,
        })
    }

    /// Multiplicative inverse `1/self` (requires `self(0) != 0`).
    fn inverse(&self) -> PyResult<Self> {
        Ok(PyFps {
            inner: self.inner.inverse().map_err(fps_error_to_py)?,
        })
    }

    /// Composition `self ∘ g` (requires `g(0) = 0`).
    fn compose(&self, g: &PyFps) -> PyResult<Self> {
        Ok(PyFps {
            inner: self.inner.compose(&g.inner).map_err(fps_error_to_py)?,
        })
    }

    /// Compositional inverse (reversion) of `self` (requires `self(0) = 0`,
    /// `self'(0) != 0`).
    fn revert(&self) -> PyResult<Self> {
        Ok(PyFps {
            inner: self.inner.revert().map_err(fps_error_to_py)?,
        })
    }

    /// Formal derivative.
    fn derivative(&self) -> Self {
        PyFps {
            inner: self.inner.derivative(),
        }
    }

    /// Formal integral (zero constant term).
    fn integral(&self) -> Self {
        PyFps {
            inner: self.inner.integral(),
        }
    }

    fn __repr__(&self) -> String {
        "Fps(...)".to_string()
    }
}

// ---------------------------------------------------------------------------
// Explicit assumptions
// ---------------------------------------------------------------------------

/// Pool-scoped assumptions for conservative simplification (stable top-level).
#[pyclass(name = "Assumptions")]
struct PyAssumptions {
    pool: Py<PyExprPool>,
    inner: CoreAssumptionContext,
}

#[pymethods]
impl PyAssumptions {
    #[new]
    fn new(pool: Py<PyExprPool>) -> Self {
        Self {
            pool,
            inner: CoreAssumptionContext::new(),
        }
    }

    /// The pool this context's predicates live in.
    ///
    /// `alkahest.context(pool=...)` reads it so a nested block that switches
    /// pools does not inherit assumptions scoped to the outer one.
    #[getter]
    fn pool(&self, py: Python<'_>) -> Py<PyExprPool> {
        self.pool.clone_ref(py)
    }

    /// Add a predicate to this context.
    ///
    /// Only positive and non-zero facts authorize conditional rewrites. Other
    /// predicates remain provenance for contradiction detection.
    fn refine(&mut self, py: Python<'_>, predicate: PyRef<PyExpr>) -> PyResult<()> {
        same_pool!("Assumptions.refine"; self.pool, predicate);
        if !predicate.pool.is(&self.pool) {
            return Err(pool_mismatch_err());
        }
        let pool = self.pool.borrow(py);
        self.inner
            .refine(predicate.id, &pool.inner)
            .map_err(assumption_error_to_py)
    }

    /// Simplify an expression under this explicit assumption context.
    ///
    /// Takes `slf` rather than `&self` so the borrow of this object is released
    /// before the GIL is: the core call runs on a copy of the context (a couple
    /// of small vectors), and a `refine` on another thread meanwhile neither
    /// waits on this call nor meets a held borrow.
    fn simplify(
        slf: &Bound<'_, Self>,
        py: Python<'_>,
        expr: PyRef<PyExpr>,
    ) -> PyResult<PyDerivedResult> {
        let (pool_py, ctx) = {
            let this = slf.borrow();
            (this.pool.clone_ref(py), this.inner.clone())
        };
        if !expr.pool.is(&pool_py) {
            return Err(pool_mismatch_err());
        }
        let derived = {
            let pool = pool_py.borrow(py);
            // Not `guard_simplify_depth`: explicit facts send *every* input
            // through the colored e-graph, so the recursion this bounds is
            // taken unconditionally here rather than only for expressions
            // carrying a static domain.
            guard_depth(&pool.inner, expr.id)?;
            // GIL released for the core call; see `py_integrate`.
            let (id, pool) = (expr.id, &pool.inner);
            py.detach(move || ctx.simplify(id, pool))
        };
        Ok(make_derived_result(py, derived, pool_py, None))
    }

    /// True when this context has a strict-positivity fact for `expr` —
    /// either an explicit `refine(x > 0)` or `expr` itself being declared
    /// with `Domain.Positive`.
    ///
    /// Agent-facing helper for composing assumptions with other APIs (e.g.
    /// filtering `solve` roots) without exposing the internal `SideCondition`
    /// representation.
    fn is_positive(&self, py: Python<'_>, expr: PyRef<PyExpr>) -> PyResult<bool> {
        same_pool!("Assumptions.is_positive"; self.pool, expr);
        if !expr.pool.is(&self.pool) {
            return Err(pool_mismatch_err());
        }
        if self
            .inner
            .facts()
            .iter()
            .any(|f| matches!(f, SideCondition::Positive(id) if *id == expr.id))
        {
            return Ok(true);
        }
        let pool = self.pool.borrow(py);
        Ok(matches!(
            pool.inner.get(expr.id),
            ExprData::Symbol {
                domain: Domain::Positive,
                ..
            }
        ))
    }

    /// Predicates explicitly asserted in this context.
    #[getter]
    fn predicates<'py>(&self, py: Python<'py>) -> Bound<'py, PyList> {
        let predicates = PyList::empty(py);
        for &id in self.inner.predicates() {
            predicates
                .append(
                    Py::new(
                        py,
                        PyExpr {
                            id,
                            pool: self.pool.clone_ref(py),
                        },
                    )
                    .unwrap(),
                )
                .unwrap();
        }
        predicates
    }
}

// ---------------------------------------------------------------------------
// PyDerivedResult
// ---------------------------------------------------------------------------

// Result envelope schema versions (P1 search-plumbing item 6).
//
// Bump `RESULT_SCHEMA_VERSION` for any change to the *envelope* shape
// returned by `DerivedResult.to_dict` / `to_json` (added/removed/renamed
// top-level keys: `kind`, `value`, `verification`, `certificate_status`,
// `steps`, `has_certificate`, ...). Bump `STEPS_SCHEMA_VERSION` for any
// change to the shape of a single `steps` entry (full-mode field names
// `rule`/`before`/`after`/`side_conditions`, or the compact-mode short-key
// mapping `r`/`s`). These are independent so a caller that only reads
// `.value` / `.verification` doesn't need to re-check its parsing when a
// `steps` internal detail changes, and vice versa. Both are exposed as
// module-level attributes (`alkahest.RESULT_SCHEMA_VERSION`) and as
// `DerivedResult` class attributes; see `docs/mdbook/src/derivations.md`.
const RESULT_SCHEMA_VERSION: u32 = 1;
const STEPS_SCHEMA_VERSION: u32 = 1;

/// One rendered derivation step: `(rule, before, after, side_conditions)`.
type StepText = (String, String, String, Vec<String>);

/// One pickled derivation step: `(rule, before, after, side_conditions)`,
/// where the expressions are indices into the pickled DAG's roots and each
/// side condition is `(kind, expr, domain)` (see `PyDerivedResult::__reduce__`).
type PickledStep = (String, usize, usize, Vec<(u8, usize, u8)>);
type PickledQuad = (usize, usize, usize, usize);
/// `(value, raw_value, steps, wrt, integration_verification_input,
/// definite_integration_input, tendsto_input, gosper_input, product_input,
/// resultant_input)`, every expression an index into the pickled roots.
type PickledDerivedMeta = (
    usize,
    usize,
    Vec<PickledStep>,
    Option<usize>,
    Option<(usize, usize)>,
    Option<PickledQuad>,
    Option<(usize, usize, usize)>,
    Option<(usize, usize, Option<(usize, usize)>)>,
    Option<PickledQuad>,
    Option<PickledQuad>,
);

fn domain_code(d: Domain) -> u8 {
    match d {
        Domain::Real => 0,
        Domain::Complex => 1,
        Domain::Integer => 2,
        Domain::Positive => 3,
        Domain::NonNegative => 4,
        Domain::NonZero => 5,
    }
}

fn domain_from_code(c: u8) -> PyResult<Domain> {
    Ok(match c {
        0 => Domain::Real,
        1 => Domain::Complex,
        2 => Domain::Integer,
        3 => Domain::Positive,
        4 => Domain::NonNegative,
        5 => Domain::NonZero,
        _ => {
            return Err(PyValueError::new_err(format!(
                "pickled DerivedResult has unknown domain code {c}"
            )))
        }
    })
}

/// A `&'static str` for a rule name read back from a pickle.
///
/// `RewriteStep::rule_name` is `&'static str` because every rule names
/// itself with a literal. An unpickled log needs the same type, so each
/// distinct name is leaked once and reused: the set of rule names is fixed
/// by the code that wrote the pickle, so this is bounded.
fn intern_rule_name(name: &str) -> &'static str {
    static NAMES: OnceLock<std::sync::Mutex<std::collections::HashMap<String, &'static str>>> =
        OnceLock::new();
    let mut names = NAMES
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if let Some(&s) = names.get(name) {
        return s;
    }
    let leaked: &'static str = Box::leak(name.to_owned().into_boxed_str());
    names.insert(name.to_owned(), leaked);
    leaked
}

/// Inclusive `(lo, hi)` bounds on a definite Gosper sum; `None` is indefinite.
type GosperBounds = Option<(ExprId, ExprId)>;
/// `(term, k, bounds)` for a Gosper sum. See [`GosperBounds`].
type GosperCertInput = (ExprId, ExprId, GosperBounds);

#[pyclass(name = "DerivedResult")]
struct PyDerivedResult {
    value: PyExpr,
    /// `.derivation`, rendered from `raw.log` on first access.
    ///
    /// Rendering is lazy because it is not free: `diff` of a 200-term
    /// polynomial logs ~1 400 steps, and printing every `before`/`after` of
    /// them — twice, once here and once for `.steps` — was ~40% of the call,
    /// paid by every caller whether or not it ever looked at the log. The text
    /// is a pure function of `raw.log` and the (append-only, immutable-node)
    /// pool, so rendering it later produces exactly the string rendering it
    /// eagerly did.
    derivation_text: OnceLock<String>,
    /// `(rule, before, after, side_conditions)` per step, backing `.steps`;
    /// rendered on first access for the same reason as `derivation_text`.
    steps_text: OnceLock<Vec<StepText>>,
    raw: DerivedExpr<ExprId>,
    /// Differentiation variable when this result comes from :func:`diff`.
    wrt: Option<ExprId>,
    /// Integrand and variable for lazy exact antiderivative verification.
    integration_verification_input: Option<(ExprId, ExprId)>,
    /// `(integrand, var, lower, upper)` for a definite integral, used to emit an
    /// interval-FTC Lean certificate (`∫ a..b f = F b − F a`) lazily.
    definite_integration_input: Option<(ExprId, ExprId, ExprId, ExprId)>,
    /// `(expr, var, lim)` for a limit, used to emit a `Filter.Tendsto`
    /// certificate lazily. `lim` is the *computed* limit value. Tendsto
    /// certificates have no rewrite log; the emitter recognises a small
    /// `x → +∞` fragment and withholds everything else (never `sorry`).
    tendsto_input: Option<(ExprId, ExprId, ExprId)>,
    /// See [`GosperCertInput`]. Emitting the rewrite log as `F = G` would be
    /// false.
    gosper_input: Option<GosperCertInput>,
    /// `(term, k, lo, hi)` for a discrete product. Only `∏_{k=1}^{n} k = n!`
    /// is certified (Mathlib `prod_Ico_id_eq_factorial`); gamma encodings stay
    /// withheld.
    product_input: Option<(ExprId, ExprId, ExprId, ExprId)>,
    /// `(p, q, var, result)` for a resultant. The log records the algorithm's
    /// input ↦ output (`p ↦ Res(p, q)`), never an equality, so the certificate
    /// states the Sylvester determinant instead.
    resultant_input: Option<(ExprId, ExprId, ExprId, ExprId)>,
}

/// Which emitter produces indefinite-integration Lean certificates
/// (`alkahest.set_lean_certificate_mode`): 0 = `"auto"` (the reflective kernel,
/// falling back to the tactic emitter), 1 = `"kernel_native"` (the kernel
/// checked by `native_decide`, falling back to tactics), 2 = `"tactic"`.
static LEAN_CERT_MODE: AtomicUsize = AtomicUsize::new(0);

const LEAN_CERT_MODES: [&str; 3] = ["auto", "kernel_native", "tactic"];

/// Select how integration Lean certificates are produced.
///
/// ``"auto"`` (the default) emits a reflective certificate checked by the
/// ``Alkahest.Kernel`` library with ``decide +kernel`` and falls back to the
/// ``HasDerivAt`` tactic emitter for shapes the kernel does not encode.
/// Definite integrals follow the same mode: the kernel's ``defint_sound``
/// first, then the tactic interval-FTC certificate.
/// ``"kernel_native"`` checks the same certificate with ``native_decide``
/// (faster on huge certificates; adds Lean's compiler to the trusted base).
/// ``"tactic"`` uses only the tactic emitter. ``certificate_status["path"]``
/// reports which one produced a certificate.
#[pyfunction]
fn set_lean_certificate_mode(mode: &str) -> PyResult<()> {
    match LEAN_CERT_MODES.iter().position(|m| *m == mode) {
        Some(i) => {
            LEAN_CERT_MODE.store(i, Ordering::Relaxed);
            Ok(())
        }
        None => Err(PyValueError::new_err(format!(
            "unknown Lean certificate mode {mode:?}; expected one of {LEAN_CERT_MODES:?}"
        ))),
    }
}

/// The current Lean certificate mode (see :func:`set_lean_certificate_mode`).
#[pyfunction]
fn lean_certificate_mode() -> &'static str {
    LEAN_CERT_MODES[LEAN_CERT_MODE.load(Ordering::Relaxed).min(2)]
}

/// An indefinite-integration certificate: `(source, path, kernel_detail)`.
/// `path` is `"kernel"`, `"kernel_native"` or `"tactic"`; `kernel_detail` is
/// why the kernel path withheld (when it was tried and did).
type IntegrationCert = (Option<String>, Option<&'static str>, Option<&'static str>);

impl PyDerivedResult {
    fn integration_certificate(
        &self,
        integrand: ExprId,
        var: ExprId,
        pool: &alkahest_core::ExprPool,
    ) -> IntegrationCert {
        let mode = LEAN_CERT_MODE.load(Ordering::Relaxed);
        let mut kernel_detail = None;
        if mode < 2 {
            let (km, path) = if mode == 1 {
                (alkahest_core::KernelCheckMode::Native, "kernel_native")
            } else {
                (alkahest_core::KernelCheckMode::Kernel, "kernel")
            };
            match alkahest_core::emit_integration_kernel_cert(
                self.raw.value,
                integrand,
                var,
                pool,
                km,
            ) {
                Ok(src) if !src.contains("sorry") && !src.contains("admit") => {
                    return (Some(src), Some(path), None);
                }
                Ok(_) => kernel_detail = Some("withheld_unsupported_node"),
                Err(e) => kernel_detail = Some(e),
            }
        }
        // `HasDerivAt (fun x => F) f x` on an explicit domain, proved from
        // F's expression tree; the older derivation-log `deriv` emitter is
        // the fallback for anything it withholds.
        if let Ok(src) =
            alkahest_core::emit_integration_hasderiv_cert(self.raw.value, integrand, var, pool)
        {
            if !src.contains("sorry") && !src.contains("admit") {
                return (Some(src), Some("tactic"), kernel_detail);
            }
        }
        let src = alkahest_core::emit_integration_cert(self.raw.value, integrand, var, pool);
        if src.is_empty() || src.contains("sorry") || src.contains("admit") {
            return (None, None, kernel_detail);
        }
        (Some(src), Some("tactic"), kernel_detail)
    }

    /// A definite-integral certificate `∫ x in a..b, f = F b - F a`, with the
    /// same `(source, path, kernel_detail)` contract as
    /// [`Self::integration_certificate`]: the reflective kernel first (unless
    /// the mode is `"tactic"`), then the interval-FTC tactic emitter.
    fn definite_certificate(
        &self,
        (integrand, var, lower, upper): (ExprId, ExprId, ExprId, ExprId),
        pool: &alkahest_core::ExprPool,
    ) -> IntegrationCert {
        let mode = LEAN_CERT_MODE.load(Ordering::Relaxed);
        let mut kernel_detail = None;
        if mode < 2 {
            let (km, path) = if mode == 1 {
                (alkahest_core::KernelCheckMode::Native, "kernel_native")
            } else {
                (alkahest_core::KernelCheckMode::Kernel, "kernel")
            };
            match alkahest_core::emit_definite_kernel_cert(integrand, var, lower, upper, pool, km) {
                Ok(src) if !src.contains("sorry") && !src.contains("admit") => {
                    return (Some(src), Some(path), None);
                }
                Ok(_) => kernel_detail = Some("withheld_unsupported_node"),
                Err(e) => kernel_detail = Some(e),
            }
        }
        let src = alkahest_core::emit_definite_integration_cert(integrand, var, lower, upper, pool);
        if src.is_empty() || src.contains("sorry") || src.contains("admit") {
            return (None, None, kernel_detail);
        }
        (Some(src), Some("tactic"), kernel_detail)
    }
}

#[pymethods]
impl PyDerivedResult {
    /// Envelope schema version for :meth:`to_dict` / :meth:`to_json`. See
    /// module-level ``alkahest.RESULT_SCHEMA_VERSION``.
    #[classattr]
    const SCHEMA_VERSION: u32 = crate::RESULT_SCHEMA_VERSION;

    /// Schema version of each entry in ``.steps`` / the ``steps`` key of
    /// :meth:`to_dict`. See module-level ``alkahest.STEPS_SCHEMA_VERSION``.
    #[classattr]
    const STEPS_SCHEMA_VERSION: u32 = crate::STEPS_SCHEMA_VERSION;

    #[getter]
    fn value(&self) -> PyExpr {
        self.value.clone()
    }

    /// Pickle support: the value, the whole derivation log and the
    /// certificate inputs, as one expression DAG (see `Expr.__reduce__`)
    /// plus the index structure that points into it.
    ///
    /// Everything a `DerivedResult` can report — ``.value``, ``.steps``,
    /// ``.derivation``, its verification status and certificates — is a
    /// function of what is pickled here, so an unpickled result answers the
    /// same questions the same way (in the pool its expressions land in; see
    /// :mod:`alkahest._pickle`).
    fn __reduce__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let mut roots: Vec<ExprId> = Vec::new();
        let mut ix = |id: ExprId| -> usize {
            roots.push(id);
            roots.len() - 1
        };
        let value = ix(self.value.id);
        let raw_value = ix(self.raw.value);
        let mut steps: Vec<PickledStep> = Vec::with_capacity(self.raw.log.steps().len());
        for step in self.raw.log.steps() {
            let before = ix(step.before);
            let after = ix(step.after);
            let conds = step
                .side_conditions
                .iter()
                .map(|c| match c {
                    SideCondition::NonZero(id) => (0u8, ix(*id), 0u8),
                    SideCondition::Positive(id) => (1u8, ix(*id), 0u8),
                    SideCondition::InDomain(id, d) => (2u8, ix(*id), domain_code(*d)),
                })
                .collect();
            steps.push((step.rule_name.to_string(), before, after, conds));
        }
        let wrt = self.wrt.map(&mut ix);
        let integ = self
            .integration_verification_input
            .map(|(a, b)| (ix(a), ix(b)));
        let definite = self
            .definite_integration_input
            .map(|(a, b, c, d)| (ix(a), ix(b), ix(c), ix(d)));
        let tendsto = self.tendsto_input.map(|(a, b, c)| (ix(a), ix(b), ix(c)));
        let gosper = self
            .gosper_input
            .map(|(a, b, bounds)| (ix(a), ix(b), bounds.map(|(c, d)| (ix(c), ix(d)))));
        let product = self
            .product_input
            .map(|(a, b, c, d)| (ix(a), ix(b), ix(c), ix(d)));
        let resultant = self
            .resultant_input
            .map(|(a, b, c, d)| (ix(a), ix(b), ix(c), ix(d)));
        let bytes = {
            let pool = self.value.pool.borrow(py);
            alkahest_core::kernel::pool_persist::dag_to_bytes(&pool.inner, &roots)
        };
        let meta: PickledDerivedMeta = (
            value, raw_value, steps, wrt, integ, definite, tendsto, gosper, product, resultant,
        );
        let helper = py.import("alkahest._pickle")?.getattr("_reduce_derived")?;
        Ok(helper
            .call1((
                self.value.pool.clone_ref(py),
                pyo3::types::PyBytes::new(py, &bytes),
                meta.into_py_any(py)?,
            ))?
            .unbind())
    }

    /// Rebuild a result pickled by `__reduce__` into `pool`. Private: the
    /// unpickler's entry point. Malformed input raises `IoError` /
    /// `ValueError`, never a panic.
    #[staticmethod]
    fn _from_pickle(
        py: Python<'_>,
        pool: Py<PyExprPool>,
        data: &[u8],
        meta: PickledDerivedMeta,
    ) -> PyResult<Self> {
        let ids = {
            let p = pool.borrow(py);
            alkahest_core::kernel::pool_persist::dag_from_bytes(&p.inner, data)
                .map_err(io_error_to_py)?
        };
        let at = |i: usize| -> PyResult<ExprId> {
            ids.get(i).copied().ok_or_else(|| {
                PyValueError::new_err(format!(
                    "pickled DerivedResult refers to expression {i} of {}",
                    ids.len()
                ))
            })
        };
        let (value, raw_value, steps, wrt, integ, definite, tendsto, gosper, product, resultant) =
            meta;
        let mut log = alkahest_core::DerivationLog::new();
        for (rule, before, after, conds) in steps {
            let side_conditions = conds
                .into_iter()
                .map(|(kind, i, d)| {
                    let id = at(i)?;
                    Ok(match kind {
                        0 => SideCondition::NonZero(id),
                        1 => SideCondition::Positive(id),
                        2 => SideCondition::InDomain(id, domain_from_code(d)?),
                        k => {
                            return Err(PyValueError::new_err(format!(
                                "pickled DerivedResult has unknown side-condition kind {k}"
                            )))
                        }
                    })
                })
                .collect::<PyResult<Vec<_>>>()?;
            log.push(RewriteStep::with_conditions(
                intern_rule_name(&rule),
                at(before)?,
                at(after)?,
                side_conditions,
            ));
        }
        let raw = DerivedExpr {
            value: at(raw_value)?,
            log,
        };
        let mut r = PyDerivedResult::new(raw, pool, wrt.map(at).transpose()?);
        r.value.id = at(value)?;
        r.integration_verification_input = integ
            .map(|(a, b)| Ok::<_, PyErr>((at(a)?, at(b)?)))
            .transpose()?;
        r.definite_integration_input = definite
            .map(|(a, b, c, d)| Ok::<_, PyErr>((at(a)?, at(b)?, at(c)?, at(d)?)))
            .transpose()?;
        r.tendsto_input = tendsto
            .map(|(a, b, c)| Ok::<_, PyErr>((at(a)?, at(b)?, at(c)?)))
            .transpose()?;
        r.gosper_input = gosper
            .map(|(a, b, bounds)| {
                let bounds = bounds
                    .map(|(c, d)| Ok::<_, PyErr>((at(c)?, at(d)?)))
                    .transpose()?;
                Ok::<_, PyErr>((at(a)?, at(b)?, bounds))
            })
            .transpose()?;
        r.product_input = product
            .map(|(a, b, c, d)| Ok::<_, PyErr>((at(a)?, at(b)?, at(c)?, at(d)?)))
            .transpose()?;
        r.resultant_input = resultant
            .map(|(a, b, c, d)| Ok::<_, PyErr>((at(a)?, at(b)?, at(c)?, at(d)?)))
            .transpose()?;
        Ok(r)
    }

    #[getter]
    fn derivation(&self, py: Python<'_>) -> &str {
        self.derivation_text.get_or_init(|| {
            let pool = self.value.pool.borrow(py);
            render_derivation(&pool.inner, &self.raw.log)
        })
    }

    #[getter]
    fn steps<'py>(&self, py: Python<'py>) -> Bound<'py, PyList> {
        let list = PyList::empty(py);
        for (rule, before, after, conds) in self.steps_text(py) {
            let d = PyDict::new(py);
            d.set_item("rule", rule).unwrap();
            d.set_item("before", before).unwrap();
            d.set_item("after", after).unwrap();
            d.set_item("side_conditions", conds).unwrap();
            list.append(d).unwrap();
        }
        list
    }

    /// Every side condition recorded by the derivation, flattened and
    /// de-duplicated (``["x != 0", ...]``).
    ///
    /// For :func:`diff` / :func:`diff_forward` of ``abs``, ``sign``,
    /// ``floor``, ``ceil``, ``round``, ``min`` or ``max`` these are the points
    /// where the almost-everywhere derivative returned does not hold (the
    /// kinks and jumps); empty for a smooth expression.
    #[getter]
    fn side_conditions(&self, py: Python<'_>) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for (_, _, _, conds) in self.steps_text(py) {
            for c in conds {
                if !out.contains(c) {
                    out.push(c.clone());
                }
            }
        }
        out
    }

    /// Lean 4 proof certificate (``.lean`` source), when the derivation log is
    /// certifiable without ``sorry`` and without false unwrapped equalities.
    ///
    /// Returns ``None`` when the log is empty, records an integration (where
    /// ``integrand = F`` would be false), the Tendsto emitter does not
    /// recognise the limit pattern, or the proof would require an admission
    /// (B3).
    #[getter]
    fn certificate(&self, py: Python<'_>) -> Option<String> {
        // Integration derivation logs construct antiderivatives; emitting them
        // as rewrite equalities is unsound (e.g. `sin x = -cos x`). They are
        // instead certified via the FTC derivative relation
        // `deriv (fun x => F) x = f` (Part A).
        if let Some((integrand, var)) = self.integration_verification_input {
            let pool_py = self.value.pool.clone_ref(py);
            let pool = pool_py.borrow(py);
            // The reflective kernel certificate first (unless the mode says
            // otherwise), then the `HasDerivAt` tactic emitters.
            return self.integration_certificate(integrand, var, &pool.inner).0;
        }
        // Definite integrals certify the sound interval-FTC equation
        // `∫ x in a..b, f x = F b - F a` (never emitted as a false rewrite).
        if let Some(input) = self.definite_integration_input {
            let pool_py = self.value.pool.clone_ref(py);
            let pool = pool_py.borrow(py);
            // The reflective kernel (`defint_sound`) first, then the tactic
            // interval-FTC emitter.
            return self.definite_certificate(input, &pool.inner).0;
        }
        // Limits certify via Filter.Tendsto. There is no rewrite log — check
        // this *before* the empty-log early return.
        if self.tendsto_input.is_some() {
            return self.tendsto_lean_source(py);
        }
        // Gosper sums certify a Finset telescope, never the false rewrite
        // `F = G` (e.g. `k = k(k−1)/2`). Check before treating the
        // integration-rule log as uncertifiable.
        if self.gosper_input.is_some() {
            return self.gosper_lean_source(py);
        }
        if self.product_input.is_some() {
            return self.product_lean_source(py);
        }
        if let Some((p, q, var, result)) = self.resultant_input {
            let pool_py = self.value.pool.clone_ref(py);
            let pool = pool_py.borrow(py);
            let src = alkahest_core::emit_resultant_cert(p, q, var, result, &pool.inner);
            if src.is_empty() || src.contains("sorry") || src.contains("admit") {
                return None;
            }
            return Some(src);
        }
        if self.raw.log.is_empty() {
            return None;
        }
        let pool_py = self.value.pool.clone_ref(py);
        let pool = pool_py.borrow(py);
        let src = alkahest_core::emit_lean_expr_wrt(&self.raw, &pool.inner, self.wrt);
        if src.is_empty() || src.contains("sorry") || src.contains("admit") {
            return None;
        }
        Some(src)
    }

    /// Why this result does (or does not) carry a Lean certificate.
    ///
    /// Returns a dict with:
    ///
    /// * ``certifiable`` — ``True`` iff :attr:`certificate` is not ``None``.
    /// * ``reason`` — stable reason code: ``"emitted"``,
    ///   ``"withheld_no_derivation"`` (nothing was rewritten, so there is
    ///   nothing to prove), ``"withheld_integration_shape"`` (the integral
    ///   falls outside the FTC fragment the emitter can encode),
    ///   ``"withheld_tendsto_shape"`` (the limit falls outside the
    ///   ``Filter.Tendsto`` fragment the emitter can encode),
    ///   ``"withheld_gosper_shape"`` (the sum falls outside the Finset
    ///   telescope fragment), ``"withheld_product_shape"`` (the product is
    ///   not the `∏ k = n!` identity), ``"withheld_resultant_shape"`` (the
    ///   Sylvester matrix is larger than 7×7 or a coefficient is too large), or
    ///   ``"withheld_uncertifiable_step"``.
    /// * ``detail`` — for a withheld indefinite integral, the specific code
    ///   from the ``HasDerivAt`` emitter (``"withheld_special_function"``,
    ///   ``"withheld_rootsum"``, ``"withheld_unsupported_function"``,
    ///   ``"withheld_unsupported_node"``, ``"withheld_constant_sign"``,
    ///   ``"withheld_identity_not_reduced"``, ``"withheld_empty_domain"``,
    ///   ``"withheld_certificate_too_large"``); ``None`` otherwise.
    /// * ``blocking_steps`` — for ``withheld_uncertifiable_step``, the list of
    ///   ``{"index", "rule", "before", "after"}`` records whose rewrite rule has
    ///   no sound Lean encoding today. This is a *diagnostic*: an empty list
    ///   with ``certifiable=False`` means the whole-derivation gate withheld
    ///   for a reason not attributable to a single step.
    ///
    /// The certifiability boundary this reports is exactly the one tabulated by
    /// :func:`alkahest.certificate_coverage`.
    #[getter]
    fn certificate_status<'py>(&self, py: Python<'py>) -> Bound<'py, PyDict> {
        let status = PyDict::new(py);
        let certifiable = self.certificate(py).is_some();
        let blocking = PyList::empty(py);

        let reason = if certifiable {
            "emitted"
        } else if self.tendsto_input.is_some() {
            "withheld_tendsto_shape"
        } else if self.gosper_input.is_some() {
            "withheld_gosper_shape"
        } else if self.product_input.is_some() {
            "withheld_product_shape"
        } else if self.resultant_input.is_some() {
            "withheld_resultant_shape"
        } else if self.integration_verification_input.is_some()
            || self.definite_integration_input.is_some()
        {
            "withheld_integration_shape"
        } else if self.raw.log.is_empty() {
            "withheld_no_derivation"
        } else {
            let pool_py = self.value.pool.clone_ref(py);
            let pool = pool_py.borrow(py);
            for (index, step) in self.raw.log.steps().iter().enumerate() {
                if alkahest_core::step_is_certifiable(step, self.wrt, &pool.inner) {
                    continue;
                }
                let record = PyDict::new(py);
                record.set_item("index", index).unwrap();
                record.set_item("rule", step.rule_name).unwrap();
                record
                    .set_item("before", pool.inner.display(step.before).to_string())
                    .unwrap();
                record
                    .set_item("after", pool.inner.display(step.after).to_string())
                    .unwrap();
                blocking.append(record).unwrap();
            }
            "withheld_uncertifiable_step"
        };

        status.set_item("certifiable", certifiable).unwrap();
        status.set_item("reason", reason).unwrap();
        // For a withheld indefinite integral: the specific reason the
        // `HasDerivAt` emitter gave (`withheld_special_function`,
        // `withheld_identity_not_reduced`, …). `None` otherwise.
        let detail: Option<&'static str> = match self.integration_verification_input {
            Some((integrand, var)) if !certifiable => {
                let pool_py = self.value.pool.clone_ref(py);
                let pool = pool_py.borrow(py);
                alkahest_core::emit_integration_hasderiv_cert(
                    self.raw.value,
                    integrand,
                    var,
                    &pool.inner,
                )
                .err()
            }
            _ => None,
        };
        status.set_item("detail", detail).unwrap();
        // Indefinite and definite integrals: which emitter produced the certificate
        // (`"kernel"`, `"kernel_native"`, `"tactic"`; `None` when withheld)
        // and, when the reflective kernel was tried and withheld, its reason.
        let (path, kernel_detail) = match self.integration_verification_input {
            Some((integrand, var)) => {
                let pool_py = self.value.pool.clone_ref(py);
                let pool = pool_py.borrow(py);
                let (_, path, kd) = self.integration_certificate(integrand, var, &pool.inner);
                (path, kd)
            }
            None => match self.definite_integration_input {
                Some(input) => {
                    let pool_py = self.value.pool.clone_ref(py);
                    let pool = pool_py.borrow(py);
                    let (_, path, kd) = self.definite_certificate(input, &pool.inner);
                    (path, kd)
                }
                None => (certifiable.then_some("tactic"), None),
            },
        };
        status.set_item("path", path).unwrap();
        status.set_item("kernel_detail", kernel_detail).unwrap();
        status.set_item("blocking_steps", blocking).unwrap();
        status
    }

    /// Machine-readable evidence metadata for this derived result.
    ///
    /// A generated Lean source artifact is not a statement that Lean has
    /// checked it. An indefinite integration result is ``exactly_verified``
    /// only when its symbolic derivative residual simplifies to zero.
    #[getter]
    fn verification<'py>(&self, py: Python<'py>) -> Bound<'py, PyDict> {
        let metadata = PyDict::new(py);
        // One dispatch for every certificate surface (`.certificate`,
        // `.certificate_status`, `.verification`, `to_lean`).
        let lean_certificate = self.certificate(py);
        let has_certificate = lean_certificate.is_some();
        // The *parametric* gate, so that an answer carrying a free parameter
        // — `∫exp(−p·x²) dx = (√π/2√p)·erf(√p·x)` — reports the evidence it was
        // actually emitted on. The plain gate binds only the integration
        // variable, leaves `p` unbound, and reports `unverified` for an answer
        // that a parameter sweep did check; that under-statement is as
        // misleading as an over-statement. With no free parameter the two are
        // the same function, so no existing status changes.
        let integration_verification =
            self.integration_verification_input
                .and_then(|(integrand, var)| {
                    let pool_py = self.value.pool.clone_ref(py);
                    let pool = pool_py.borrow(py);
                    core_verify_antiderivative_parametric(
                        self.raw.value,
                        integrand,
                        var,
                        &pool.inner,
                    )
                });
        metadata
            .set_item(
                "status",
                if integration_verification == Some(AntiderivativeVerification::Exact) {
                    "exactly_verified"
                } else if integration_verification == Some(AntiderivativeVerification::Numeric) {
                    "numerically_checked"
                } else if has_certificate {
                    "certificate_available"
                } else {
                    "unverified"
                },
            )
            .unwrap();
        metadata
            .set_item(
                "evidence",
                if integration_verification == Some(AntiderivativeVerification::Exact) {
                    "antiderivative_derivative_identity"
                } else if integration_verification == Some(AntiderivativeVerification::Numeric) {
                    "antiderivative_numeric_samples"
                } else if has_certificate {
                    "derivation_log"
                } else {
                    "none"
                },
            )
            .unwrap();
        metadata.set_item("externally_verified", false).unwrap();
        metadata
            .set_item(
                "artifact_format",
                if has_certificate { Some("lean4") } else { None },
            )
            .unwrap();

        let side_conditions = PyList::empty(py);
        if let Some(steps) = self.steps_text.get() {
            for (_, _, _, conditions) in steps {
                for condition in conditions {
                    side_conditions.append(condition).unwrap();
                }
            }
        } else {
            // Render only the side conditions — the same strings `.steps`
            // would carry — rather than forcing every `before`/`after` too.
            let pool = self.value.pool.borrow(py);
            for step in self.raw.log.steps() {
                for condition in &step.side_conditions {
                    side_conditions
                        .append(render_side_condition_or_depth(&pool.inner, condition))
                        .unwrap();
                }
            }
        }
        metadata
            .set_item("side_conditions", side_conditions)
            .unwrap();
        metadata
            .set_item(
                "method",
                if integration_verification == Some(AntiderivativeVerification::Exact) {
                    "in_kernel_symbolic_residual"
                } else if integration_verification == Some(AntiderivativeVerification::Numeric) {
                    "floating_point_samples"
                } else {
                    "derivation_log"
                },
            )
            .unwrap();
        metadata
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!("DerivedResult(value={})", self.value.__repr__(py)?))
    }

    fn __bool__(&self, py: Python<'_>) -> bool {
        !expr_is_zero(py, &self.value)
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>, _py: Python<'_>) -> PyResult<bool> {
        if let Ok(other_dr) = other.cast::<PyDerivedResult>() {
            return Ok(expr_ids_equal(&self.value, &other_dr.borrow().value));
        }
        if let Ok(other_expr) = other.extract::<PyRef<PyExpr>>() {
            return Ok(expr_ids_equal(&self.value, &other_expr));
        }
        Ok(false)
    }

    /// Stable, versioned dict envelope for machine/agent consumers.
    ///
    /// ``mode="full"`` (default) carries the same information as
    /// ``.steps`` / ``.verification`` / ``.certificate_status`` combined
    /// under one discriminated envelope (``kind="alkahest.derived_result"``,
    /// versioned by :attr:`SCHEMA_VERSION` / :attr:`STEPS_SCHEMA_VERSION`).
    ///
    /// ``mode="compact"`` is strictly smaller and intended for hot loops /
    /// tight agent context budgets:
    ///
    /// * ``steps`` entries drop ``before``/``after`` (usually the largest
    ///   strings in a derivation — the single biggest token cost) and use
    ///   short keys: ``r`` (rule name) and ``s`` (``side_conditions``,
    ///   *omitted entirely* when the list is empty).
    /// * ``verification`` is pruned to ``status`` and
    ///   ``externally_verified`` only — the two fields that carry the
    ///   honesty signal (whether this result is verified, and whether that
    ///   verification happened out-of-process). ``verification["status"]``
    ///   is **never** renamed, abbreviated, or omitted in compact mode.
    /// * ``certificate_status`` is pruned to ``certifiable`` and
    ///   ``reason``; the ``blocking_steps`` diagnostic list (which repeats
    ///   ``before``/``after`` expression text) is dropped.
    ///
    /// Neither mode ever includes the Lean certificate source text — use
    /// the :attr:`certificate` getter for that. ``has_certificate`` (a
    /// bool) plus ``certificate_status.reason`` is enough to know whether a
    /// certificate exists and why not, without paying for the source.
    ///
    /// Raises ``ValueError`` for any ``mode`` other than ``"full"`` /
    /// ``"compact"``.
    #[pyo3(signature = (mode="full"))]
    fn to_dict<'py>(&self, py: Python<'py>, mode: &str) -> PyResult<Bound<'py, PyDict>> {
        let compact = derived_result_mode_is_compact(mode)?;

        let has_certificate = self.certificate(py).is_some();
        let verification_full = self.verification(py);
        let certificate_status_full = self.certificate_status(py);

        let out = PyDict::new(py);
        out.set_item("kind", "alkahest.derived_result")?;
        out.set_item("schema_version", RESULT_SCHEMA_VERSION)?;
        out.set_item("steps_schema_version", STEPS_SCHEMA_VERSION)?;
        out.set_item("value", self.value.__str__(py)?)?;

        if compact {
            let verification = PyDict::new(py);
            verification.set_item(
                "status",
                verification_full
                    .get_item("status")?
                    .expect("verification always sets status"),
            )?;
            verification.set_item(
                "externally_verified",
                verification_full
                    .get_item("externally_verified")?
                    .expect("verification always sets externally_verified"),
            )?;
            out.set_item("verification", verification)?;

            let certificate_status = PyDict::new(py);
            certificate_status.set_item(
                "certifiable",
                certificate_status_full
                    .get_item("certifiable")?
                    .expect("certificate_status always sets certifiable"),
            )?;
            certificate_status.set_item(
                "reason",
                certificate_status_full
                    .get_item("reason")?
                    .expect("certificate_status always sets reason"),
            )?;
            out.set_item("certificate_status", certificate_status)?;
        } else {
            out.set_item("verification", verification_full)?;
            out.set_item("certificate_status", certificate_status_full)?;
        }

        out.set_item("steps", self.steps_dict_list(py, compact))?;
        out.set_item("has_certificate", has_certificate)?;
        Ok(out)
    }

    /// ``json.dumps(self.to_dict(mode=mode))``, via Python's own ``json``
    /// module so the output matches what an agent's own ``json.dumps``
    /// would produce. See :meth:`to_dict` for the schema.
    #[pyo3(signature = (mode="full"))]
    fn to_json(&self, py: Python<'_>, mode: &str) -> PyResult<String> {
        derived_result_mode_is_compact(mode)?;
        let dict = self.to_dict(py, mode)?;
        let json = PyModule::import(py, "json")?;
        json.getattr("dumps")?.call1((dict,))?.extract()
    }
}

/// Shared `mode` validation for `to_dict` / `to_json`. Returns `true` for
/// `"compact"`, `false` for `"full"`.
fn derived_result_mode_is_compact(mode: &str) -> PyResult<bool> {
    match mode {
        "full" => Ok(false),
        "compact" => Ok(true),
        other => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "DerivedResult.to_dict/to_json: mode must be 'full' or 'compact', got {other:?}"
        ))),
    }
}

impl PyDerivedResult {
    /// A result for `raw` in `pool_py`, with no certificate inputs set and the
    /// derivation text left to be rendered on first access.
    fn new(raw: DerivedExpr<ExprId>, pool_py: Py<PyExprPool>, wrt: Option<ExprId>) -> Self {
        PyDerivedResult {
            value: PyExpr {
                id: raw.value,
                pool: pool_py,
            },
            derivation_text: OnceLock::new(),
            steps_text: OnceLock::new(),
            raw,
            wrt,
            integration_verification_input: None,
            definite_integration_input: None,
            tendsto_input: None,
            gosper_input: None,
            product_input: None,
            resultant_input: None,
        }
    }

    /// The per-step text behind `.steps`, rendered on first access.
    fn steps_text(&self, py: Python<'_>) -> &[StepText] {
        self.steps_text.get_or_init(|| {
            let pool = self.value.pool.borrow(py);
            render_steps(&pool.inner, &self.raw.log)
        })
    }

    /// Lean source for a `Filter.Tendsto` certificate, when `tendsto_input`
    /// is set and the emitter recognises the pattern without `sorry`.
    fn tendsto_lean_source(&self, py: Python<'_>) -> Option<String> {
        let (expr, var, lim) = self.tendsto_input?;
        let pool_py = self.value.pool.clone_ref(py);
        let pool = pool_py.borrow(py);
        let src = alkahest_core::emit_tendsto_cert(expr, var, lim, &pool.inner);
        if src.is_empty() || src.contains("sorry") || src.contains("admit") {
            None
        } else {
            Some(src)
        }
    }

    /// Lean source for a Gosper `Finset.sum` certificate.
    fn gosper_lean_source(&self, py: Python<'_>) -> Option<String> {
        let (term, k, bounds) = self.gosper_input?;
        let pool_py = self.value.pool.clone_ref(py);
        let pool = pool_py.borrow(py);
        let src = alkahest_core::emit_gosper_cert(term, k, bounds, &pool.inner);
        if src.is_empty() || src.contains("sorry") || src.contains("admit") {
            None
        } else {
            Some(src)
        }
    }

    /// Lean source for a `Finset.prod` factorial certificate.
    fn product_lean_source(&self, py: Python<'_>) -> Option<String> {
        let (term, k, lo, hi) = self.product_input?;
        let pool_py = self.value.pool.clone_ref(py);
        let pool = pool_py.borrow(py);
        let src = alkahest_core::emit_product_cert(term, k, lo, hi, &pool.inner);
        if src.is_empty() || src.contains("sorry") || src.contains("admit") {
            None
        } else {
            Some(src)
        }
    }

    /// `steps` list for [`PyDerivedResult::to_dict`]. Full mode mirrors the
    /// `.steps` getter exactly (`rule`/`before`/`after`/`side_conditions`);
    /// compact mode uses short keys and drops `before`/`after`, omitting
    /// `s` entirely when `side_conditions` is empty.
    fn steps_dict_list<'py>(&self, py: Python<'py>, compact: bool) -> Bound<'py, PyList> {
        let list = PyList::empty(py);
        for (rule, before, after, conds) in self.steps_text(py) {
            let d = PyDict::new(py);
            if compact {
                d.set_item("r", rule).unwrap();
                if !conds.is_empty() {
                    d.set_item("s", conds).unwrap();
                }
            } else {
                d.set_item("rule", rule).unwrap();
                d.set_item("before", before).unwrap();
                d.set_item("after", after).unwrap();
                d.set_item("side_conditions", conds).unwrap();
            }
            list.append(d).unwrap();
        }
        list
    }
}

/// Render `id`, unless printing it would overflow the stack.
///
/// `ExprPool::display` is a structural recursion — it is the same printer
/// behind `str(expr)`, and it segfaults somewhere past 24 000 levels. Every
/// entry point that hands an expression straight to it guards the *input*, but
/// a derivation log is not an input: it comes back from an operation, holding
/// whatever subexpressions the rules happened to fire on. Since `simplify`
/// stopped refusing deep inputs, a log can legitimately contain a step far
/// deeper than any printer can walk.
///
/// So this reports the depth instead of the text. A caller reading a
/// derivation gets a step it can see happened and a reason it cannot read it,
/// rather than a dead interpreter — and the `value` the result is actually for
/// is unaffected either way.
fn render_expr_or_depth(pool: &ExprPool, id: ExprId) -> String {
    match alkahest_core::check_expr_depth(pool, id) {
        Ok(()) => pool.display(id).to_string(),
        Err(e) => format!("<expression too deep to render: depth {}>", e.depth),
    }
}

/// [`render_expr_or_depth`] for the expression inside a side condition.
fn render_side_condition_or_depth(pool: &ExprPool, cond: &SideCondition) -> String {
    match cond {
        SideCondition::NonZero(id) => format!("{} ≠ 0", render_expr_or_depth(pool, *id)),
        SideCondition::Positive(id) => format!("{} > 0", render_expr_or_depth(pool, *id)),
        SideCondition::InDomain(id, d) => {
            format!("{} ∈ {:?}", render_expr_or_depth(pool, *id), d)
        }
    }
}

/// The `derivation` string, falling back to [`render_expr_or_depth`] only when
/// some step is too deep for the printer.
///
/// The common case still goes through `DerivationLog::display_with`, so the
/// text a caller has always seen is produced by the same code that always
/// produced it and cannot drift from it.
fn render_derivation(pool: &ExprPool, log: &alkahest_core::DerivationLog) -> String {
    let printable = |id: ExprId| alkahest_core::check_expr_depth(pool, id).is_ok();
    let all_printable = log.steps().iter().all(|step| {
        printable(step.before)
            && printable(step.after)
            && step.side_conditions.iter().all(|c| match c {
                SideCondition::NonZero(id)
                | SideCondition::Positive(id)
                | SideCondition::InDomain(id, _) => printable(*id),
            })
    });
    if all_printable {
        return log.display_with(pool).to_string();
    }
    // Mirrors `DerivationLog`'s own `LogDisplay`, with the two expression
    // renderings and the side conditions routed through the depth check.
    let mut out = String::new();
    for (i, step) in log.steps().iter().enumerate() {
        if i > 0 {
            out.push('\n');
        }
        out.push_str(&format!(
            "step {}: {} applied to {} → {}",
            i + 1,
            step.rule_name,
            render_expr_or_depth(pool, step.before),
            render_expr_or_depth(pool, step.after)
        ));
        for cond in &step.side_conditions {
            out.push_str(&format!(
                "  [{}]",
                render_side_condition_or_depth(pool, cond)
            ));
        }
    }
    out
}

/// Every step of `log` as `(rule, before, after, side_conditions)` text.
fn render_steps(pool: &ExprPool, log: &alkahest_core::DerivationLog) -> Vec<StepText> {
    log.steps()
        .iter()
        .map(|step| {
            let before_str = render_expr_or_depth(pool, step.before);
            let after_str = render_expr_or_depth(pool, step.after);
            let conds: Vec<String> = step
                .side_conditions
                .iter()
                .map(|c| render_side_condition_or_depth(pool, c))
                .collect();
            (step.rule_name.to_string(), before_str, after_str, conds)
        })
        .collect()
}

/// Wrap a core result for Python. Renders nothing: `.derivation` / `.steps`
/// are produced from the stored log on first access (see
/// [`PyDerivedResult::derivation_text`]).
fn make_derived_result(
    _py: Python<'_>,
    derived: alkahest_core::DerivedExpr<alkahest_core::ExprId>,
    pool_py: Py<PyExprPool>,
    wrt: Option<ExprId>,
) -> PyDerivedResult {
    PyDerivedResult::new(derived, pool_py, wrt)
}

/// Post-process a :class:`DerivedResult` with algebraic :func:`simplify` when
/// ``context(simplify=True)`` is active (Python layer calls this).
#[pyfunction]
#[pyo3(name = "_derived_result_context_simplify")]
fn py_derived_result_context_simplify(
    py: Python<'_>,
    dr: PyRef<PyDerivedResult>,
) -> PyResult<PyDerivedResult> {
    let pool_py = dr.value.pool.clone_ref(py);
    let simplified = {
        let pool = pool_py.borrow(py);
        let (id, pool) = (dr.value.id, &pool.inner);
        py.detach(|| core_simplify(id, pool))
    };
    if simplified.value == dr.value.id {
        return Ok(PyDerivedResult {
            value: dr.value.clone(),
            // Cloning a not-yet-rendered cell is free; a rendered one carries
            // its text over rather than rendering it a second time.
            derivation_text: dr.derivation_text.clone(),
            steps_text: dr.steps_text.clone(),
            raw: dr.raw.clone(),
            wrt: dr.wrt,
            integration_verification_input: dr.integration_verification_input,
            definite_integration_input: dr.definite_integration_input,
            tendsto_input: dr.tendsto_input,
            gosper_input: dr.gosper_input,
            product_input: dr.product_input,
            resultant_input: dr.resultant_input,
        });
    }
    let mut log = dr.raw.log.clone();
    log.push(RewriteStep::simple(
        "context_simplify",
        dr.raw.value,
        simplified.value,
    ));
    let merged = DerivedExpr {
        value: simplified.value,
        log: log.merge(simplified.log),
    };
    let mut result = make_derived_result(py, merged, pool_py, dr.wrt);
    result.integration_verification_input = dr.integration_verification_input;
    result.definite_integration_input = dr.definite_integration_input;
    result.tendsto_input = dr.tendsto_input;
    result.gosper_input = dr.gosper_input;
    result.product_input = dr.product_input;
    result.resultant_input = dr.resultant_input;
    Ok(result)
}

// ---------------------------------------------------------------------------
// Module-level functions: named math functions
// ---------------------------------------------------------------------------

/// `name(expr)` for an `Expr` or a Python number (`sin(2)` is `sin` of the
/// exact integer `2`, in the ambient pool — see [`default_pool`]).
fn make_func(py: Python<'_>, name: &str, expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    let (pool, ids) = func_operands(py, name, &[expr])?;
    let id = pool.borrow(py).inner.func(name, ids);
    Ok(PyExpr { id, pool })
}

#[pyfunction]
fn sin(py: Python<'_>, expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_func(py, "sin", expr)
}

#[pyfunction]
fn cos(py: Python<'_>, expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_func(py, "cos", expr)
}

#[pyfunction]
fn exp(py: Python<'_>, expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_func(py, "exp", expr)
}

#[pyfunction]
fn log(py: Python<'_>, expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_func(py, "log", expr)
}

#[pyfunction]
fn sqrt(py: Python<'_>, expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_func(py, "sqrt", expr)
}

/// Symbolic complex conjugation (stable top-level export).
#[pyfunction]
fn conjugate(py: Python<'_>, expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_func(py, "conjugate", expr)
}

/// Symbolic real-part constructor (stable top-level export).
#[pyfunction]
fn re(py: Python<'_>, expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_func(py, "re", expr)
}

/// Symbolic imaginary-part constructor (stable top-level export).
#[pyfunction]
fn im(py: Python<'_>, expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_func(py, "im", expr)
}

/// Principal argument (`Arg ∈ (−π, π]`; stable top-level export).
///
/// Only domain-safe literal simplifications are applied; branch-cut cases
/// remain symbolic.
#[pyfunction]
fn arg(py: Python<'_>, expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_func(py, "arg", expr)
}

// V1-12: expanded primitive registry
#[pyfunction]
fn tan(py: Python<'_>, expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_func(py, "tan", expr)
}

#[pyfunction]
fn sinh(py: Python<'_>, expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_func(py, "sinh", expr)
}

#[pyfunction]
fn cosh(py: Python<'_>, expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_func(py, "cosh", expr)
}

#[pyfunction]
fn tanh(py: Python<'_>, expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_func(py, "tanh", expr)
}

#[pyfunction]
fn asin(py: Python<'_>, expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_func(py, "asin", expr)
}

#[pyfunction]
fn acos(py: Python<'_>, expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_func(py, "acos", expr)
}

#[pyfunction]
fn atan(py: Python<'_>, expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_func(py, "atan", expr)
}

#[pyfunction]
fn asinh(py: Python<'_>, expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_func(py, "asinh", expr)
}

#[pyfunction]
fn acosh(py: Python<'_>, expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_func(py, "acosh", expr)
}

#[pyfunction]
fn atanh(py: Python<'_>, expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_func(py, "atanh", expr)
}

#[pyfunction]
fn erf(py: Python<'_>, expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_func(py, "erf", expr)
}

#[pyfunction]
fn erfc(py: Python<'_>, expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_func(py, "erfc", expr)
}

/// ``erfi(x) = -i·erf(i·x)``, the imaginary error function (DLMF 7.2.3).
/// ``d/dx erfi(x) = (2/√π)·exp(x²)``; the closed form of ``∫exp(x²) dx``.
#[pyfunction]
fn erfi(py: Python<'_>, expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_func(py, "erfi", expr)
}

// ── Exponential-integral family ─────────────────────────────────────────────
//
// Conventions follow DLMF §6.2 and are documented on
// `alkahest_core::primitive::expint`.  `Ci`, `Chi` and `li` are complex on the
// negative reals; the numeric kernels refuse there rather than returning a
// real part, so numeric evaluation reports "no value" instead of a wrong one.

/// ``Ei(x)``, the exponential integral (DLMF 6.2.5). ``d/dx Ei(x) = exp(x)/x``.
#[pyfunction]
fn exp_integral_ei(py: Python<'_>, expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_func(py, "Ei", expr)
}

/// ``li(x)``, the logarithmic integral (DLMF 6.2.8), a Cauchy principal value
/// for ``x > 1``. ``d/dx li(x) = 1/log(x)``.
#[pyfunction]
fn log_integral(py: Python<'_>, expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_func(py, "li", expr)
}

/// ``Si(x)``, the sine integral (DLMF 6.2.9). ``d/dx Si(x) = sin(x)/x``.
#[pyfunction]
fn sin_integral(py: Python<'_>, expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_func(py, "Si", expr)
}

/// ``Ci(x)``, the cosine integral (DLMF 6.2.11). ``d/dx Ci(x) = cos(x)/x``.
#[pyfunction]
fn cos_integral(py: Python<'_>, expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_func(py, "Ci", expr)
}

/// ``Shi(x)``, the hyperbolic sine integral (DLMF 6.2.15).
/// ``d/dx Shi(x) = sinh(x)/x``.
#[pyfunction]
fn sinh_integral(py: Python<'_>, expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_func(py, "Shi", expr)
}

/// ``Chi(x)``, the hyperbolic cosine integral (DLMF 6.2.16).
/// ``d/dx Chi(x) = cosh(x)/x``.
#[pyfunction]
fn cosh_integral(py: Python<'_>, expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_func(py, "Chi", expr)
}

#[pyfunction]
#[pyo3(name = "abs")]
fn abs_expr(py: Python<'_>, expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_func(py, "abs", expr)
}

#[pyfunction]
fn sign(py: Python<'_>, expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_func(py, "sign", expr)
}

#[pyfunction]
fn floor(py: Python<'_>, expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_func(py, "floor", expr)
}

#[pyfunction]
fn ceil(py: Python<'_>, expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_func(py, "ceil", expr)
}

#[pyfunction]
#[pyo3(name = "round")]
fn round_expr(py: Python<'_>, expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_func(py, "round", expr)
}

#[pyfunction]
fn gamma(py: Python<'_>, expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_func(py, "gamma", expr)
}

/// Lambert W, the inverse of ``w*exp(w)``: ``W(x)*exp(W(x)) == x``.
///
/// ``k = 0`` (default) is the principal branch ``W₀``, real on
/// ``[-1/e, ∞)`` with values ``≥ -1``. ``k = -1`` is the lower real branch
/// ``W₋₁`` (the same node as :func:`lambert_wm1`), real on ``[-1/e, 0)`` with
/// values ``≤ -1``. Together they give every real solution of ``w*exp(w) = x``:
/// two for ``-1/e < x < 0``. Any other ``k`` raises ``ValueError``.
///
/// Stable top-level export (also re-exported from ``alkahest.experimental``).
#[pyfunction]
#[pyo3(signature = (expr, k = 0))]
fn lambert_w(py: Python<'_>, expr: &Bound<'_, PyAny>, k: i64) -> PyResult<PyExpr> {
    match k {
        0 => make_func(py, "lambert_w", expr),
        -1 => make_func(py, "lambert_wm1", expr),
        _ => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "lambert_w: only the real branches k = 0 and k = -1 are available, got k = {k}"
        ))),
    }
}

/// Lower real branch of Lambert W, ``W₋₁(x)``.
///
/// Defined for ``-1/e <= x < 0``, where it decreases from ``W₋₁(-1/e) = -1``
/// to ``-∞`` as ``x → 0⁻``; it solves ``w*exp(w) = x`` with ``w <= -1``
/// (``lambert_w`` gives the other root, ``w >= -1``). Evaluates in ``f64`` and
/// in certified ball arithmetic; outside the domain it has no real value.
/// ``d/dx W₋₁(x) = W₋₁(x)/(x*(1 + W₋₁(x)))``. Simplifies ``W₋₁(a*exp(a)) = a``
/// for rational ``a <= -1`` and ``W₋₁(-log(2)/2) = -2*log(2)``.
///
/// Example::
///
///     >>> w = alkahest.lambert_wm1(pool.rational(-1, 4))
///     >>> alkahest.eval_expr(w, {})   # mpmath.lambertw(-0.25, -1)
///     -2.15329236411035
#[pyfunction]
fn lambert_wm1(py: Python<'_>, expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_func(py, "lambert_wm1", expr)
}

/// Digamma ψ(x) = Γ′(x)/Γ(x).
///
/// Stable top-level export (also re-exported from ``alkahest.experimental``).
#[pyfunction]
fn digamma(py: Python<'_>, expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_func(py, "digamma", expr)
}

/// Bessel function of the first kind, order 0: J₀(x).
///
/// Stable top-level export (also re-exported from ``alkahest.experimental``).
#[pyfunction]
fn bessel_j0(py: Python<'_>, expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_func(py, "bessel_j0", expr)
}

/// Bessel function of the first kind, order 1: J₁(x).
///
/// Stable top-level export (also re-exported from ``alkahest.experimental``).
#[pyfunction]
fn bessel_j1(py: Python<'_>, expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_func(py, "bessel_j1", expr)
}

/// Trigamma ψ₁(x) = ψ′(x) = Σ_{k≥0} (x+k)⁻².
///
/// This is what ``digamma`` differentiates to.  ``trigamma`` itself does not
/// differentiate: the polygamma ladder ψ₀ → ψ₁ → ψ₂ → … has no closed-form
/// terminator without a binary ``polygamma(n, x)``, so ``diff(trigamma(x), x)``
/// raises ``E-DIFF-001`` rather than returning something wrong.
///
/// Stable top-level export.
#[pyfunction]
fn trigamma(py: Python<'_>, expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_func(py, "trigamma", expr)
}

/// Fresnel sine integral ``S(x) = ∫₀ˣ sin(π t²/2) dt``.
///
/// **Normalised (π/2) convention** — DLMF §7.2(iii), Abramowitz & Stegun §7.3,
/// SymPy ``fresnels``, SciPy ``scipy.special.fresnel``, Mathematica
/// ``FresnelS``.  ``S(∞) = 1/2``.  The unnormalised ``∫₀ˣ sin(t²) dt`` is a
/// *different* function (it tends to ``√(π/8) ≈ 0.6267``), and mixing the two
/// is a silent factor-of-``√(π/2)`` error.
///
/// ``d/dx S(x) = sin(π x²/2)``.
///
/// Stable top-level export.
#[pyfunction]
fn fresnels(py: Python<'_>, expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_func(py, "fresnels", expr)
}

/// Fresnel cosine integral ``C(x) = ∫₀ˣ cos(π t²/2) dt``.
///
/// Same normalised (π/2) convention as :func:`fresnels`; ``C(∞) = 1/2`` and
/// ``d/dx C(x) = cos(π x²/2)``.
///
/// Stable top-level export.
#[pyfunction]
fn fresnelc(py: Python<'_>, expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_func(py, "fresnelc", expr)
}

/// Dilogarithm ``Li₂(x) = Σ_{k≥1} xᵏ/k²``, principal branch.
///
/// The branch cut runs along ``[1, ∞)`` (DLMF §25.12(i), Lewin §1.1,
/// Mathematica ``PolyLog[2, z]``).  ``Li₂`` is real on ``(−∞, 1]`` — the
/// endpoint included, ``Li₂(1) = π²/6`` — and numeric evaluation declines for
/// ``x > 1``, where the principal value is complex.
///
/// ``d/dx Li₂(x) = −log(1 − x)/x``.
///
/// Alkahest ships ``dilog`` rather than a general ``polylog(s, x)``: see the
/// module documentation of ``alkahest-core/src/primitive/polylog.rs`` for the
/// reasoning (``∂Li_s/∂s`` has no closed form, and the rigorous Taylor tier is
/// unary).  ``Li₁(x)`` needs no primitive — it is ``-log(1 - x)``.
///
/// Stable top-level export.
#[pyfunction]
fn dilog(py: Python<'_>, expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_func(py, "dilog", expr)
}

/// Heaviside step `θ(x)` (registered primitive; `θ(0) = 1/2`).
///
/// Surfaced under `alkahest.experimental` to avoid mutating the frozen
/// top-level `__all__` (the constructor pairs with the experimental Laplace
/// transform — PR #152).
#[pyfunction]
fn heaviside(py: Python<'_>, expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_func(py, "heaviside", expr)
}

/// Dirac delta `δ(x)` (registered primitive; derivative of `heaviside`).
///
/// Surfaced under `alkahest.experimental` (see [`heaviside`]).
#[pyfunction]
fn dirac_delta(py: Python<'_>, expr: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_func(py, "diracdelta", expr)
}

fn make_binary_func(
    py: Python<'_>,
    name: &str,
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
) -> PyResult<PyExpr> {
    let (pool, ids) = func_operands(py, name, &[a, b])?;
    let id = pool.borrow(py).inner.func(name, ids);
    Ok(PyExpr { id, pool })
}

#[pyfunction]
fn atan2(py: Python<'_>, y: &Bound<'_, PyAny>, x: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_binary_func(py, "atan2", y, x)
}

#[pyfunction]
#[pyo3(name = "min")]
fn min_expr(py: Python<'_>, a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_binary_func(py, "min", a, b)
}

#[pyfunction]
#[pyo3(name = "max")]
fn max_expr(py: Python<'_>, a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_binary_func(py, "max", a, b)
}

fn make_ternary_func(
    py: Python<'_>,
    name: &str,
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
    c: &Bound<'_, PyAny>,
) -> PyResult<PyExpr> {
    let (pool, ids) = func_operands(py, name, &[a, b, c])?;
    let id = pool.borrow(py).inner.func(name, ids);
    Ok(PyExpr { id, pool })
}

// ── Elliptic special functions (parameter convention m = k²) ──────────────────

/// Complete elliptic integral of the first kind, `EllipticK(m)`.
#[pyfunction]
fn elliptic_k(py: Python<'_>, m: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_func(py, "EllipticK", m)
}

/// Elliptic integral of the second kind.
///
/// `elliptic_e(m)` is the *complete* integral `EllipticE(m)`.
/// `elliptic_e(phi, m)` is the *incomplete* integral `EllipticE(phi, m)`.
#[pyfunction]
#[pyo3(signature = (arg1, arg2=None))]
fn elliptic_e(
    py: Python<'_>,
    arg1: &Bound<'_, PyAny>,
    arg2: Option<Bound<'_, PyAny>>,
) -> PyResult<PyExpr> {
    match arg2 {
        None => make_func(py, "EllipticE", arg1),
        Some(m) => make_binary_func(py, "EllipticE", arg1, &m),
    }
}

/// Incomplete elliptic integral of the first kind, `EllipticF(phi, m)`.
#[pyfunction]
fn elliptic_f(py: Python<'_>, phi: &Bound<'_, PyAny>, m: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_binary_func(py, "EllipticF", phi, m)
}

/// Jacobi elliptic sine `JacobiSN(u, m)` (parameter `m = k²`).
#[pyfunction]
fn jacobi_sn(py: Python<'_>, u: &Bound<'_, PyAny>, m: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_binary_func(py, "JacobiSN", u, m)
}

/// Jacobi elliptic cosine `JacobiCN(u, m)` (parameter `m = k²`).
#[pyfunction]
fn jacobi_cn(py: Python<'_>, u: &Bound<'_, PyAny>, m: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_binary_func(py, "JacobiCN", u, m)
}

/// Jacobi delta amplitude `JacobiDN(u, m)` (parameter `m = k²`).
#[pyfunction]
fn jacobi_dn(py: Python<'_>, u: &Bound<'_, PyAny>, m: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_binary_func(py, "JacobiDN", u, m)
}

/// Jacobi amplitude `JacobiAmplitude(u, m)`, the inverse of `EllipticF(phi, m)`.
#[pyfunction]
fn jacobi_am(py: Python<'_>, u: &Bound<'_, PyAny>, m: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    make_binary_func(py, "JacobiAmplitude", u, m)
}

/// Weierstrass `℘(z; g2, g3)` as a symbolic node `WeierstrassP(z, g2, g3)`,
/// parametrised by its invariants (`℘'² = 4℘³ − g2·℘ − g3`). Not to be
/// confused with `experimental.weierstrass_p(z, tau)`, a numeric evaluator
/// parametrised by the period ratio.
#[pyfunction]
fn weierstrass_wp(
    py: Python<'_>,
    z: &Bound<'_, PyAny>,
    g2: &Bound<'_, PyAny>,
    g3: &Bound<'_, PyAny>,
) -> PyResult<PyExpr> {
    make_ternary_func(py, "WeierstrassP", z, g2, g3)
}

/// `℘'(z; g2, g3)` as a symbolic node `WeierstrassPPrime(z, g2, g3)`.
#[pyfunction]
fn weierstrass_wp_prime(
    py: Python<'_>,
    z: &Bound<'_, PyAny>,
    g2: &Bound<'_, PyAny>,
    g3: &Bound<'_, PyAny>,
) -> PyResult<PyExpr> {
    make_ternary_func(py, "WeierstrassPPrime", z, g2, g3)
}

/// Incomplete elliptic integral of the third kind, `EllipticPi(n, phi, m)`.
#[pyfunction]
fn elliptic_pi(
    py: Python<'_>,
    n: &Bound<'_, PyAny>,
    phi: &Bound<'_, PyAny>,
    m: &Bound<'_, PyAny>,
) -> PyResult<PyExpr> {
    make_ternary_func(py, "EllipticPi", n, phi, m)
}

// ---------------------------------------------------------------------------
// Module-level: simplify and diff
// ---------------------------------------------------------------------------

#[pyfunction]
#[pyo3(name = "simplify")]
fn py_simplify(py: Python<'_>, expr: PyRef<PyExpr>) -> PyResult<PyDerivedResult> {
    let derived = {
        let pool = expr.pool.borrow(py);
        guard_simplify_depth(&pool.inner, expr.id)?;
        // GIL released for the core call; see `py_integrate` for why this is
        // sound (and why budgets / assumption scopes / cancellation still
        // apply: the work stays on this thread).
        let (id, pool) = (expr.id, &pool.inner);
        py.detach(|| alkahest_core::simplify_full(id, pool))
    };
    reject_division_by_zero(py, &expr, derived.value)?;
    let pool_py = expr.pool.clone_ref(py);
    Ok(make_derived_result(py, derived, pool_py, None))
}

/// `alkahest.alkahest._simplify_core(expr)` — the rule engine alone, without
/// the domain passes `simplify` adds (and without its division-by-zero
/// refusal). Private: for library code that uses `simplify` as a *normaliser*
/// and relies on its spelling (e.g. `controls` after `cancel`), where a
/// smaller but differently factored form is not wanted.
#[pyfunction]
#[pyo3(name = "_simplify_core")]
fn py_simplify_core(py: Python<'_>, expr: PyRef<PyExpr>) -> PyResult<PyDerivedResult> {
    let derived = {
        let pool = expr.pool.borrow(py);
        guard_depth(&pool.inner, expr.id)?;
        let (id, pool) = (expr.id, &pool.inner);
        py.detach(|| core_simplify(id, pool))
    };
    let pool_py = expr.pool.clone_ref(py);
    Ok(make_derived_result(py, derived, pool_py, None))
}

/// Refuse a simplification result that divides by an exact zero.
///
/// `simplify(1/(x - x))` used to return `0^-1` as a success: the denominator
/// collapses to `0`, and the rule engine (rightly) declines to give `0^-1` a
/// value, so the undefined power came back looking like an answer. Writing
/// `1/0` with literals raises `ZeroDivisionError` at construction; this is the
/// same error for a zero that only appears once the expression is simplified,
/// as the coded `DomainError` `E-DOMAIN-001` (also a `ZeroDivisionError`).
fn reject_division_by_zero(py: Python<'_>, expr: &PyExpr, value: ExprId) -> PyResult<()> {
    let pool = expr.pool.borrow(py);
    if alkahest_core::find_division_by_zero(value, &pool.inner).is_none() {
        return Ok(());
    }
    let shown = pool.inner.display(expr.id).to_string();
    drop(pool);
    Err(division_by_zero_error(
        py,
        format!("division by zero: a denominator of {shown} simplifies to 0"),
    ))
}

/// `E-DOMAIN-001` as `alkahest.DivisionByZeroError` — a `DomainError` that is
/// also a `ZeroDivisionError`, so it matches both the coded hierarchy and the
/// exception `1/0` raises. Falls back to a plain `DomainError` if the Python
/// package has not defined the subclass (the bare extension module).
fn division_by_zero_error(py: Python<'_>, message: String) -> PyErr {
    let code = "E-DOMAIN-001";
    let remediation = "the expression is undefined everywhere: check the denominator before \
                       dividing (it is identically zero)";
    let class = py
        .import("alkahest")
        .and_then(|m| m.getattr("DivisionByZeroError"));
    match class {
        Ok(cls) => {
            let full_msg = format!("[{code}] {message}\nRemediation: {remediation}");
            match cls.call1((full_msg,)) {
                Ok(exc) => {
                    exc.setattr("code", code).ok();
                    exc.setattr("remediation", remediation).ok();
                    exc.setattr("span", py.None()).ok();
                    PyErr::from_value(exc)
                }
                Err(_) => domain_error(py, code, message, remediation),
            }
        }
        Err(_) => domain_error(py, code, message, remediation),
    }
}

/// Python-visible configuration for the e-graph simplifier.
///
/// All arguments are keyword-only with the same defaults as the Rust `EgraphConfig`.
#[pyclass(from_py_object, name = "EgraphConfig")]
#[derive(Clone)]
struct PyEgraphConfig {
    inner: EgraphConfig,
}

#[pymethods]
impl PyEgraphConfig {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        shrink_iters = NonNeg(5),
        explore_iters = NonNeg(3),
        const_fold_iters = NonNeg(3),
        node_limit = None,
        iter_limit = None,
        include_trig_rules = true,
        include_log_exp_rules = true,
        disjoint_schedule = true,
    ))]
    fn new(
        shrink_iters: NonNeg<usize>,
        explore_iters: NonNeg<usize>,
        const_fold_iters: NonNeg<usize>,
        node_limit: Option<NonNeg<usize>>,
        iter_limit: Option<NonNeg<usize>>,
        include_trig_rules: bool,
        include_log_exp_rules: bool,
        disjoint_schedule: bool,
    ) -> Self {
        PyEgraphConfig {
            inner: EgraphConfig {
                shrink_iters: shrink_iters.0,
                explore_iters: explore_iters.0,
                const_fold_iters: const_fold_iters.0,
                node_limit: node_limit.map(|n| n.0),
                iter_limit: iter_limit.map(|n| n.0),
                include_trig_rules,
                include_log_exp_rules,
                disjoint_schedule,
            },
        }
    }

    #[getter]
    fn shrink_iters(&self) -> usize {
        self.inner.shrink_iters
    }

    #[getter]
    fn explore_iters(&self) -> usize {
        self.inner.explore_iters
    }

    #[getter]
    fn const_fold_iters(&self) -> usize {
        self.inner.const_fold_iters
    }

    #[getter]
    fn node_limit(&self) -> Option<usize> {
        self.inner.node_limit
    }

    #[getter]
    fn iter_limit(&self) -> Option<usize> {
        self.inner.iter_limit
    }

    #[getter]
    fn include_trig_rules(&self) -> bool {
        self.inner.include_trig_rules
    }

    #[getter]
    fn include_log_exp_rules(&self) -> bool {
        self.inner.include_log_exp_rules
    }

    #[getter]
    fn disjoint_schedule(&self) -> bool {
        self.inner.disjoint_schedule
    }
}

#[pyfunction]
#[pyo3(name = "simplify_egraph")]
fn py_simplify_egraph(py: Python<'_>, expr: PyRef<PyExpr>) -> PyResult<PyDerivedResult> {
    let derived = {
        let pool = expr.pool.borrow(py);
        guard_depth(&pool.inner, expr.id)?;
        let (id, pool) = (expr.id, &pool.inner);
        py.detach(|| core_simplify_egraph(id, pool))
    };
    let pool_py = expr.pool.clone_ref(py);
    Ok(make_derived_result(py, derived, pool_py, None))
}

/// Simplify using the e-graph backend with a custom [`EgraphConfig`].
///
/// Use this when you want to disable specific rule sets (e.g. trig or log/exp
/// rules) or tune the phase iteration counts.
#[pyfunction]
#[pyo3(name = "simplify_egraph_with")]
fn py_simplify_egraph_with(
    py: Python<'_>,
    expr: PyRef<PyExpr>,
    config: PyRef<PyEgraphConfig>,
) -> PyResult<PyDerivedResult> {
    let derived = {
        let pool = expr.pool.borrow(py);
        guard_depth(&pool.inner, expr.id)?;
        let (id, pool, config) = (expr.id, &pool.inner, &config.inner);
        py.detach(|| core_simplify_egraph_with(id, pool, config, &SizeCost))
    };
    let pool_py = expr.pool.clone_ref(py);
    Ok(make_derived_result(py, derived, pool_py, None))
}

#[pyfunction]
#[pyo3(name = "diff")]
fn py_diff(py: Python<'_>, expr: PyRef<PyExpr>, var: PyRef<PyExpr>) -> PyResult<PyDerivedResult> {
    same_pool!("diff"; expr, var);
    let derived = {
        let pool = expr.pool.borrow(py);
        guard_depth(&pool.inner, expr.id)?;
        // GIL released for the core call; see `py_integrate`.
        let (id, var_id, pool) = (expr.id, var.id, &pool.inner);
        py.detach(|| core_diff(id, var_id, pool))
            .map_err(diff_error_to_py)?
    };
    // `diff(1/(x + 2x - 3x), x)` came back as `0·0⁻¹ + …`, a success: the
    // input is undefined everywhere, which is the same error `simplify` gives.
    reject_division_by_zero(py, &expr, derived.value)?;
    let pool_py = expr.pool.clone_ref(py);
    Ok(make_derived_result(py, derived, pool_py, Some(var.id)))
}

#[pyfunction]
#[pyo3(name = "diff_forward")]
fn py_diff_forward(
    py: Python<'_>,
    expr: PyRef<PyExpr>,
    var: PyRef<PyExpr>,
) -> PyResult<PyDerivedResult> {
    same_pool!("diff_forward"; expr, var);
    let derived = {
        let pool = expr.pool.borrow(py);
        guard_depth(&pool.inner, expr.id)?;
        let (id, var_id, pool) = (expr.id, var.id, &pool.inner);
        py.detach(|| core_diff_forward(id, var_id, pool))
            .map_err(diff_error_to_py)?
    };
    let pool_py = expr.pool.clone_ref(py);
    Ok(make_derived_result(py, derived, pool_py, Some(var.id)))
}

// ---------------------------------------------------------------------------
// V2-7 — Forward declarations (factorization result types reference these)
// ---------------------------------------------------------------------------

#[pyclass(name = "UniPoly")]
struct PyUniPoly {
    inner: UniPoly,
}

#[pyclass(name = "MultiPoly")]
struct PyMultiPoly {
    /// Term map and/or FLINT form, each built on first use: a chain of large
    /// products, GCDs and factorisations converts each polynomial into FLINT
    /// once, and a FLINT result back only when its terms are read.
    inner: LazyMultiPoly,
    /// When set (e.g. from `from_symbolic`), `__str__` uses user symbol names.
    pool: Option<Py<PyExprPool>>,
}

fn merge_mp_pool(a: &Option<Py<PyExprPool>>, b: &Option<Py<PyExprPool>>) -> Option<Py<PyExprPool>> {
    clone_opt_py(a).or_else(|| clone_opt_py(b))
}

// ---------------------------------------------------------------------------
// V2-7 — Factorization result types
// ---------------------------------------------------------------------------

#[pyclass(name = "UniPolyFactorization")]
struct PyUniPolyFactorization {
    inner: UniPolyFactorization,
    original: UniPoly,
}

#[pymethods]
impl PyUniPolyFactorization {
    #[getter]
    fn unit(&self) -> String {
        self.inner.unit.to_string()
    }

    fn factor_list(&self) -> Vec<(PyUniPoly, u32)> {
        self.inner
            .factors
            .iter()
            .map(|(p, e)| (PyUniPoly { inner: p.clone() }, *e))
            .collect()
    }

    /// Exact in-kernel reconstruction evidence for this factorization.
    #[getter]
    fn verification<'py>(&self, py: Python<'py>) -> Bound<'py, PyDict> {
        factor_verification_dict(py, self.inner.verifies_product(&self.original))
    }
}

#[pyclass(name = "MultiPolyFactorization")]
struct PyMultiPolyFactorization {
    inner: MultiPolyFactorization,
    original: MultiPoly,
}

#[pymethods]
impl PyMultiPolyFactorization {
    #[getter]
    fn unit(&self) -> String {
        self.inner.unit.to_string()
    }

    fn factor_list(&self) -> Vec<(PyMultiPoly, u32)> {
        self.inner
            .factors
            .iter()
            .map(|(p, e)| {
                (
                    PyMultiPoly {
                        inner: p.clone().into(),
                        pool: None,
                    },
                    *e,
                )
            })
            .collect()
    }

    /// Exact in-kernel reconstruction evidence for this factorization.
    #[getter]
    fn verification<'py>(&self, py: Python<'py>) -> Bound<'py, PyDict> {
        factor_verification_dict(py, self.inner.verifies_product(&self.original))
    }
}

fn factor_verification_dict<'py>(py: Python<'py>, verified: bool) -> Bound<'py, PyDict> {
    let result = PyDict::new(py);
    result
        .set_item(
            "status",
            if verified {
                "exactly_verified"
            } else {
                "unverified"
            },
        )
        .unwrap();
    result.set_item("evidence", "factor_product").unwrap();
    result
        .set_item("method", "in_kernel_exact_reconstruction")
        .unwrap();
    result.set_item("lean_checked", false).unwrap();
    result
}

#[pyclass(name = "UniPolyFactorModP")]
struct PyUniPolyFactorModP {
    inner: UniPolyFactorModP,
    unit: u64,
}

#[pymethods]
impl PyUniPolyFactorModP {
    #[getter]
    fn modulus(&self) -> u64 {
        self.inner.modulus
    }

    /// The leading coefficient ``u`` of the input mod ``p``: the input is
    /// ``u * prod(f**e for f, e in factor_list())`` with every ``f`` monic.
    #[getter]
    fn unit(&self) -> u64 {
        self.unit
    }

    fn factor_list(&self) -> Vec<(Vec<u64>, u32)> {
        self.inner.factors.clone()
    }
}

// ---------------------------------------------------------------------------
// PyUniPoly
// ---------------------------------------------------------------------------

#[pymethods]
impl PyUniPoly {
    #[staticmethod]
    fn from_symbolic(py: Python<'_>, expr: PyRef<PyExpr>, var: PyRef<PyExpr>) -> PyResult<Self> {
        same_pool!("UniPoly.from_symbolic"; expr, var);
        let pool = expr.pool.borrow(py);
        guard_depth(&pool.inner, expr.id)?;
        UniPoly::from_symbolic(expr.id, var.id, &pool.inner)
            .map(|p| PyUniPoly { inner: p })
            .map_err(conv_error_to_py)
    }

    /// Construct a `UniPoly` from coefficients (constant term first).
    ///
    /// Each coefficient may be a Python ``int`` or an integer ``Expr`` from the
    /// same pool as *var*.
    ///
    /// ```python
    /// p = ExprPool()
    /// x = p.symbol("x")
    /// # -1 + x^2  (coefficients in ascending degree order)
    /// poly = UniPoly.from_coefficients([-1, 0, 1], x)
    /// # also accepted:
    /// poly = UniPoly.from_coefficients([p.integer(-1), p.integer(0), p.integer(1)], x)
    /// ```
    ///
    /// Raises `TypeError` if any coefficient is not an int / integer expression.
    /// Raises `OverflowError` if any coefficient overflows `i64`.
    #[staticmethod]
    fn from_coefficients(
        py: Python<'_>,
        coefficients: Vec<Bound<'_, PyAny>>,
        var: PyRef<'_, PyExpr>,
    ) -> PyResult<Self> {
        let pool = var.pool.borrow(py);
        let mut i64_coeffs: Vec<i64> = Vec::with_capacity(coefficients.len());
        for (idx, coeff) in coefficients.iter().enumerate() {
            if let Ok(n) = coeff.extract::<i64>() {
                i64_coeffs.push(n);
                continue;
            }
            if let Ok(expr) = coeff.extract::<PyRef<PyExpr>>() {
                same_pool!("UniPoly.from_coefficients"; var, expr);
                match pool.inner.get(expr.id) {
                    alkahest_core::ExprData::Integer(bi) => {
                        let n = bi.0.to_i64().ok_or_else(|| {
                            PyOverflowError::new_err(format!(
                                "UniPoly.from_coefficients: coefficient at index {idx} overflows i64"
                            ))
                        })?;
                        i64_coeffs.push(n);
                        continue;
                    }
                    _ => {
                        return Err(PyTypeError::new_err(format!(
                            "UniPoly.from_coefficients: coefficient at index {idx} is not an integer expression"
                        )));
                    }
                }
            }
            return Err(PyTypeError::new_err(format!(
                "UniPoly.from_coefficients: coefficient at index {idx} must be int or integer Expr"
            )));
        }
        let coeffs = alkahest_core::FlintPoly::from_coefficients(&i64_coeffs);
        Ok(PyUniPoly {
            inner: UniPoly {
                var: var.id,
                coeffs,
            },
        })
    }

    /// Coefficients in ascending degree order, as exact Python `int`s.
    ///
    /// Lossless for coefficients of any size. This used to go through
    /// `coefficients_i64()`, which does not merely saturate — it returned `0`
    /// for anything past `i64`, so `2**100 * x**2 + 1` came back as
    /// `[1, 0, 0]`: a quadratic reading as the constant `1`, with no exception
    /// and no flag. That is exactly the silent-error class this project gates
    /// against, and it is reachable from ordinary use, since `factor_z`,
    /// resultants and pseudo-division all grow coefficients past 64 bits.
    fn coefficients(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        self.inner
            .coefficients()
            .iter()
            .map(|c| bigint::int_to_py(py, c))
            .collect()
    }

    /// Leading (highest-degree) coefficient, as an exact Python `int`.
    ///
    /// `0` for the zero polynomial, matching `degree == -1` there.  Lossless
    /// for coefficients of any size, as `coefficients()` also now is — so both
    /// are safe on the output of `factor_z`, resultants and pseudo-division,
    /// where the coefficients grow past 64 bits.
    ///
    /// A property, not a method: it is a single FLINT coefficient read.
    #[getter]
    fn leading_coeff(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        bigint::int_to_py(py, &self.inner.leading_coeff())
    }

    /// Degree of the polynomial (`-1` for the zero polynomial).
    #[getter]
    fn degree(&self) -> i64 {
        self.inner.degree()
    }

    /// True if this is the zero polynomial.
    #[getter]
    fn is_zero(&self) -> bool {
        self.inner.is_zero()
    }

    fn __add__(&self, other: PyRef<PyUniPoly>) -> PyUniPoly {
        PyUniPoly {
            inner: &self.inner + &other.inner,
        }
    }

    fn __sub__(&self, other: PyRef<PyUniPoly>) -> PyUniPoly {
        PyUniPoly {
            inner: &self.inner - &other.inner,
        }
    }

    fn __mul__(&self, other: PyRef<PyUniPoly>) -> PyResult<PyUniPoly> {
        // Checked: a product past the dense-degree ceiling is refused with
        // E-POLY-004 before FLINT's allocation can abort the process.
        self.inner
            .checked_mul(&other.inner)
            .map(|inner| PyUniPoly { inner })
            .map_err(conv_error_to_py)
    }

    fn __pow__(&self, exp: u32, _modulo: Option<Py<PyAny>>) -> PyResult<PyUniPoly> {
        self.inner
            .checked_pow(exp)
            .map(|inner| PyUniPoly { inner })
            .map_err(conv_error_to_py)
    }

    fn __floordiv__(&self, other: PyRef<PyUniPoly>) -> PyResult<PyUniPoly> {
        self.inner
            .pseudo_divrem(&other.inner)
            .map(|(q, _)| PyUniPoly { inner: q })
            .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("//: variable mismatch"))
    }

    fn __mod__(&self, other: PyRef<PyUniPoly>) -> PyResult<PyUniPoly> {
        self.inner
            .pseudo_divrem(&other.inner)
            .map(|(_, r)| PyUniPoly { inner: r })
            .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("%: variable mismatch"))
    }

    fn gcd(&self, other: PyRef<PyUniPoly>) -> PyResult<PyUniPoly> {
        self.inner
            .gcd(&other.inner)
            .map(|p| PyUniPoly { inner: p })
            .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("gcd: variable mismatch"))
    }

    /// Factor over ℤ (FLINT; ``x**n ± 1`` and ``u**n * x**n ± v**n`` through
    /// cyclotomic polynomials).
    ///
    /// ``factor_list()`` is in a canonical order that depends only on the
    /// factors: ascending degree, then coefficients compared as signed
    /// integers from the leading term down, then multiplicity. ``x**12 - 1``
    /// gives ``x - 1, x + 1, x**2 - x + 1, x**2 + 1, x**2 + x + 1,
    /// x**4 - x**2 + 1``.
    fn factor_z(&self, py: Python<'_>) -> PyResult<PyUniPolyFactorization> {
        // GIL released for the FLINT call; see `py_integrate`.
        let poly = &self.inner;
        py.detach(|| poly.factor_z())
            .map(|inner| PyUniPolyFactorization {
                inner,
                original: self.inner.clone(),
            })
            .map_err(factor_error_to_py)
    }

    fn __repr__(&self) -> String {
        format!("UniPoly({})", self.inner)
    }

    fn __str__(&self) -> String {
        self.inner.to_string()
    }
}

// ---------------------------------------------------------------------------
// PyMultiPoly
// ---------------------------------------------------------------------------

#[pymethods]
impl PyMultiPoly {
    /// Build a multivariate polynomial from a symbolic expression.
    ///
    /// If *vars* is omitted, free symbols of *expr* are used (sorted by
    /// internal id for a deterministic order).
    #[staticmethod]
    #[pyo3(signature = (expr, vars=None))]
    fn from_symbolic(
        py: Python<'_>,
        expr: PyRef<PyExpr>,
        vars: Option<Vec<PyRef<PyExpr>>>,
    ) -> PyResult<Self> {
        same_pool!("MultiPoly.from_symbolic"; expr, vars);
        let pool = expr.pool.borrow(py);
        guard_depth(&pool.inner, expr.id)?;
        let var_ids: Vec<_> = match vars {
            Some(v) => v.iter().map(|v| v.id).collect(),
            None => alkahest_core::collect_free_vars(expr.id, &pool.inner),
        };
        MultiPoly::from_symbolic(expr.id, var_ids, &pool.inner)
            .map(|p| PyMultiPoly {
                inner: p.into(),
                pool: Some(expr.pool.clone_ref(py)),
            })
            .map_err(conv_error_to_py)
    }

    /// True if this is the zero polynomial.
    #[getter]
    fn is_zero(&self) -> bool {
        self.inner.is_zero()
    }

    /// Highest total degree over all terms (`0` for the zero polynomial).
    #[getter]
    fn total_degree(&self) -> u32 {
        self.inner.as_multipoly().total_degree()
    }

    fn integer_content(&self) -> String {
        self.inner.as_multipoly().integer_content().to_string()
    }

    fn __add__(&self, other: PyRef<PyMultiPoly>) -> PyResult<PyMultiPoly> {
        same_pool!("MultiPoly.__add__"; self.pool, other.pool);
        if !self.inner.compatible_with(&other.inner) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "MultiPoly arithmetic requires matching variable lists",
            ));
        }
        Ok(PyMultiPoly {
            inner: self.inner.add(&other.inner),
            pool: merge_mp_pool(&self.pool, &other.pool),
        })
    }

    fn __sub__(&self, other: PyRef<PyMultiPoly>) -> PyResult<PyMultiPoly> {
        same_pool!("MultiPoly.__sub__"; self.pool, other.pool);
        if !self.inner.compatible_with(&other.inner) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "MultiPoly arithmetic requires matching variable lists",
            ));
        }
        Ok(PyMultiPoly {
            inner: self.inner.sub(&other.inner),
            pool: merge_mp_pool(&self.pool, &other.pool),
        })
    }

    fn __mul__(&self, other: PyRef<PyMultiPoly>) -> PyResult<PyMultiPoly> {
        same_pool!("MultiPoly.__mul__"; self.pool, other.pool);
        if !self.inner.compatible_with(&other.inner) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "MultiPoly arithmetic requires matching variable lists",
            ));
        }
        Ok(PyMultiPoly {
            // Checked: an exponent past u32 is refused (E-POLY-004), never wrapped.
            inner: self
                .inner
                .checked_mul(&other.inner)
                .map_err(conv_error_to_py)?,
            pool: merge_mp_pool(&self.pool, &other.pool),
        })
    }

    fn primitive_part(&self) -> PyMultiPoly {
        PyMultiPoly {
            inner: self.inner.as_multipoly().primitive_part().into(),
            pool: clone_opt_py(&self.pool),
        }
    }

    /// GCD over ℤ (multivariate FLINT).
    fn gcd(&self, other: PyRef<PyMultiPoly>) -> PyResult<PyMultiPoly> {
        same_pool!("MultiPoly.gcd"; self.pool, other.pool);
        self.inner
            .gcd(&other.inner)
            .map(|inner| PyMultiPoly {
                inner,
                pool: merge_mp_pool(&self.pool, &other.pool),
            })
            .ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err(
                    "gcd: incompatible variable lists or zero polynomial",
                )
            })
    }

    /// Factor over ℤ (multivariate FLINT).
    ///
    /// ``factor_list()`` is in a canonical order that depends only on the
    /// factors: ascending total degree, then coefficients over the monomials
    /// in descending lexicographic order (variables in ring order), then
    /// multiplicity.
    fn factor_z(&self, py: Python<'_>) -> PyResult<PyMultiPolyFactorization> {
        // GIL released for the FLINT call; see `py_integrate`.
        let poly = &self.inner;
        py.detach(|| poly.factor_z())
            .map(|inner| PyMultiPolyFactorization {
                inner,
                original: self.inner.as_multipoly().clone(),
            })
            .map_err(factor_error_to_py)
    }

    fn __repr__(&self) -> String {
        format!("MultiPoly({})", self.inner.as_multipoly())
    }

    fn __str__(&self, py: Python<'_>) -> String {
        if let Some(ref pool_py) = self.pool {
            let pool = pool_py.borrow(py);
            self.inner.as_multipoly().display_with(&pool.inner)
        } else {
            self.inner.as_multipoly().to_string()
        }
    }
}

// ---------------------------------------------------------------------------
// PyRationalFunction
// ---------------------------------------------------------------------------

/// Convert a `UniPoly` into a univariate `MultiPoly` over the same variable.
///
/// `MultiPoly` stores terms as `BTreeMap<Vec<u32>, rug::Integer>` where the
/// key is the exponent vector (one entry per variable, trailing zeros omitted).
/// The constant term has key `vec![]`.
fn unipoly_to_multipoly(p: &UniPoly) -> MultiPoly {
    let vars = vec![p.var];
    let coeffs = p.coefficients(); // Vec<rug::Integer>, ascending degree
    let mut terms = std::collections::BTreeMap::new();
    for (i, coeff) in coeffs.into_iter().enumerate() {
        if coeff != 0 {
            let exp: Vec<u32> = if i == 0 { vec![] } else { vec![i as u32] };
            terms.insert(exp, coeff);
        }
    }
    MultiPoly { vars, terms }
}

#[pyclass(name = "RationalFunction")]
struct PyRationalFunction {
    inner: RationalFunction,
    pool: Option<Py<PyExprPool>>,
}

#[pymethods]
impl PyRationalFunction {
    /// Construct a `RationalFunction` from two `UniPoly` numerator / denominator.
    ///
    /// ```python
    /// p = ExprPool()
    /// x = p.symbol("x")
    /// numer = UniPoly.from_coefficients([p.integer(-1), p.integer(0), p.integer(1)], x)  # x²-1
    /// denom = UniPoly.from_coefficients([p.integer(-1), p.integer(1)], x)                # x-1
    /// rf = RationalFunction(numer, denom)  # → (x+1)  after GCD reduction
    /// ```
    ///
    /// Raises `ValueError` if `denom` is the zero polynomial.
    #[new]
    fn from_unipolys(numer: PyRef<'_, PyUniPoly>, denom: PyRef<'_, PyUniPoly>) -> PyResult<Self> {
        let n = unipoly_to_multipoly(&numer.inner);
        let d = unipoly_to_multipoly(&denom.inner);
        RationalFunction::new(n, d)
            .map(|r| PyRationalFunction {
                inner: r,
                pool: None,
            })
            .map_err(conv_error_to_py)
    }

    #[staticmethod]
    fn from_symbolic(
        py: Python<'_>,
        numer: PyRef<PyExpr>,
        denom: PyRef<PyExpr>,
        vars: Vec<PyRef<PyExpr>>,
    ) -> PyResult<Self> {
        same_pool!("RationalFunction.from_symbolic"; numer, denom, vars);
        let var_ids: Vec<_> = vars.iter().map(|v| v.id).collect();
        let pool = numer.pool.borrow(py);
        guard_depth_all(&pool.inner, &[numer.id, denom.id])?;
        RationalFunction::from_symbolic(numer.id, denom.id, var_ids, &pool.inner)
            .map(|r| PyRationalFunction {
                inner: r,
                pool: Some(numer.pool.clone_ref(py)),
            })
            .map_err(conv_error_to_py)
    }

    /// True if the numerator is the zero polynomial.
    #[getter]
    fn is_zero(&self) -> bool {
        self.inner.is_zero()
    }

    fn numer(&self) -> PyMultiPoly {
        PyMultiPoly {
            inner: self.inner.numer.clone().into(),
            pool: clone_opt_py(&self.pool),
        }
    }

    fn denom(&self) -> PyMultiPoly {
        PyMultiPoly {
            inner: self.inner.denom.clone().into(),
            pool: clone_opt_py(&self.pool),
        }
    }

    fn __add__(&self, other: PyRef<PyRationalFunction>) -> PyResult<PyRationalFunction> {
        same_pool!("RationalFunction.__add__"; self.pool, other.pool);
        (self.inner.clone() + other.inner.clone())
            .map(|r| PyRationalFunction {
                inner: r,
                pool: merge_mp_pool(&self.pool, &other.pool),
            })
            .map_err(conv_error_to_py)
    }

    fn __sub__(&self, other: PyRef<PyRationalFunction>) -> PyResult<PyRationalFunction> {
        same_pool!("RationalFunction.__sub__"; self.pool, other.pool);
        (self.inner.clone() - other.inner.clone())
            .map(|r| PyRationalFunction {
                inner: r,
                pool: merge_mp_pool(&self.pool, &other.pool),
            })
            .map_err(conv_error_to_py)
    }

    fn __mul__(&self, other: PyRef<PyRationalFunction>) -> PyResult<PyRationalFunction> {
        same_pool!("RationalFunction.__mul__"; self.pool, other.pool);
        (self.inner.clone() * other.inner.clone())
            .map(|r| PyRationalFunction {
                inner: r,
                pool: merge_mp_pool(&self.pool, &other.pool),
            })
            .map_err(conv_error_to_py)
    }

    fn __truediv__(&self, other: PyRef<PyRationalFunction>) -> PyResult<PyRationalFunction> {
        same_pool!("RationalFunction.__truediv__"; self.pool, other.pool);
        (self.inner.clone() / other.inner.clone())
            .map(|r| PyRationalFunction {
                inner: r,
                pool: merge_mp_pool(&self.pool, &other.pool),
            })
            .map_err(conv_error_to_py)
    }

    fn __neg__(&self) -> PyRationalFunction {
        PyRationalFunction {
            inner: -self.inner.clone(),
            pool: clone_opt_py(&self.pool),
        }
    }

    fn __repr__(&self) -> String {
        format!("RationalFunction({})", self.inner)
    }

    fn __str__(&self, py: Python<'_>) -> String {
        if let Some(ref pool_py) = self.pool {
            let pool = pool_py.borrow(py);
            self.inner.display_with(&pool.inner)
        } else {
            self.inner.to_string()
        }
    }
}

// ---------------------------------------------------------------------------
// Module
// ---------------------------------------------------------------------------

/// Integrate, with the GIL **released** for the duration of the core call.
///
/// `integrate` is one of the two engines that honour `alkahest.Budget` /
/// `request_cancel()` (see `docs/mdbook/src/budgets.md`). Holding the GIL for
/// the whole run made that promise half-true: a watchdog thread calling
/// `request_cancel()` could not execute a single bytecode until the call it
/// wanted to cancel had already finished, so only a flag set *before* the call
/// was ever observed — the opposite of what a fan-out search loop needs.
///
/// The idiom is `py_simplify_par`'s, and the safety argument is the same one:
/// `ExprPool` is `Send + Sync` and interns through a lock-free index, and this
/// is strictly weaker than what `simplify_par` already does (Rayon workers on
/// the same pool, concurrently). Nothing under `core_integrate` touches a
/// `Python` token. The budget itself is thread-local, and `detach` does
/// not move the work to another thread — it only drops the GIL on this one — so
/// the active `Budget` frame is still the caller's.
#[pyfunction]
#[pyo3(name = "integrate")]
fn py_integrate(
    py: Python<'_>,
    expr: PyRef<PyExpr>,
    var: PyRef<PyExpr>,
) -> PyResult<PyDerivedResult> {
    same_pool!("integrate"; expr, var);
    let derived = {
        let pool_ref = expr.pool.borrow(py);
        guard_depth(&pool_ref.inner, expr.id)?;
        // Bind out of the `PyRef` first: it carries a `Python` marker and so is
        // not `Sync`, but the pool and ids themselves are safe to send.
        let (id, var_id, pool) = (expr.id, var.id, &pool_ref.inner);
        py.detach(|| core_integrate(id, var_id, pool))
            .map_err(integrate_error_to_py)?
    };
    let pool_py = expr.pool.clone_ref(py);
    let mut result = make_derived_result(py, derived, pool_py, None);
    result.integration_verification_input = Some((expr.id, var.id));
    Ok(result)
}

#[pyfunction]
#[pyo3(name = "integrate_definite")]
fn py_integrate_definite(
    py: Python<'_>,
    expr: PyRef<PyExpr>,
    var: PyRef<PyExpr>,
    lower: PyRef<PyExpr>,
    upper: PyRef<PyExpr>,
) -> PyResult<PyDerivedResult> {
    same_pool!("integrate_definite"; expr, var, lower, upper);
    let derived = {
        let pool = expr.pool.borrow(py);
        guard_depth_all(&pool.inner, &[expr.id, var.id, lower.id, upper.id])?;
        // GIL released for the core call; see `py_integrate`.
        let (id, var_id, lo, hi, pool) = (expr.id, var.id, lower.id, upper.id, &pool.inner);
        py.detach(|| core_integrate_definite(id, var_id, lo, hi, pool))
            .map_err(integrate_error_to_py)?
    };
    let pool_py = expr.pool.clone_ref(py);
    let mut result = make_derived_result(py, derived, pool_py, None);
    result.definite_integration_input = Some((expr.id, var.id, lower.id, upper.id));
    Ok(result)
}

/// The result of a Risch–Norman (parallel Risch) attempt, returned by
/// :func:`alkahest.experimental.integrate_parallel_risch`.
///
/// **A declined result is not a non-elementarity verdict.**  This object has
/// exactly two states — solved, carrying a verification-gated antiderivative,
/// or declined, carrying a human-readable reason.  There is deliberately no
/// state meaning "no elementary antiderivative exists": the heuristic cannot
/// establish that, and the caller must not infer it.  ``exp(x**2)`` (genuinely
/// non-elementary) and ``1/(x**2+1)`` (which is ``atan(x)``, but needs a
/// constant field larger than ℚ) both come back declined, and nothing here
/// distinguishes them.
///
/// See the Rust module docs (``alkahest_cas::integrate::norman``) for the
/// covered class and the full limitations list.
#[pyclass(name = "ParallelRischResult")]
struct PyParallelRischResult {
    antiderivative: Option<alkahest_core::ExprId>,
    verification: Option<&'static str>,
    reason: Option<String>,
    pool: Py<PyExprPool>,
}

#[pymethods]
impl PyParallelRischResult {
    /// ``True`` when a verified antiderivative was found.
    #[getter]
    fn solved(&self) -> bool {
        self.antiderivative.is_some()
    }

    /// How ``d/dx F == f`` was established: ``"exact"`` (the symbolic residual
    /// simplified to zero) or ``"numeric"`` (sampled agreement only).  ``None``
    /// when the attempt was declined.
    #[getter]
    fn verification(&self) -> Option<&'static str> {
        self.verification
    }

    /// Why the heuristic declined, or ``None`` when it solved.  Informational
    /// only — never a statement about the integrand's integrability.
    #[getter]
    fn reason(&self) -> Option<String> {
        self.reason.clone()
    }

    /// The antiderivative, or ``None`` when the attempt was declined.
    fn antiderivative(&self, py: Python<'_>) -> Option<PyExpr> {
        self.antiderivative.map(|id| PyExpr {
            id,
            pool: self.pool.clone_ref(py),
        })
    }

    fn __repr__(&self, py: Python<'_>) -> String {
        match self.antiderivative {
            Some(id) => {
                let pool = self.pool.borrow(py);
                format!(
                    "ParallelRischResult(solved=True, verification={:?}, antiderivative={})",
                    self.verification.unwrap_or("exact"),
                    alkahest_core::kernel::display::render_unicode(id, &pool.inner)
                )
            }
            None => format!(
                "ParallelRischResult(solved=False, reason={:?})",
                self.reason.as_deref().unwrap_or("")
            ),
        }
    }
}

/// `alkahest.experimental.integrate_parallel_risch(expr, var) -> ParallelRischResult`
///
/// The Risch–Norman ("parallel Risch") heuristic: posit
/// ``F = P/Q + Σ dⱼ·log(pⱼ)`` over the monomial basis of
/// ``ℚ(x, exp …, log …)``, differentiate, and solve one linear system over ℚ
/// instead of building a differential-field tower.  Norman & Moore (1977);
/// Davenport (1982); Bronstein, *Structure theorems for parallel integration*
/// (2007) for the algebraic-independence precondition.
///
/// This does **not** raise on failure and does **not** go through
/// :func:`alkahest.integrate`'s routing — it is a separate, measurable entry
/// point.  It returns a :class:`ParallelRischResult`; read that class's
/// documentation before acting on a declined result.
#[pyfunction]
#[pyo3(name = "integrate_parallel_risch")]
fn py_integrate_parallel_risch(
    py: Python<'_>,
    expr: PyRef<PyExpr>,
    var: PyRef<PyExpr>,
) -> PyResult<PyParallelRischResult> {
    same_pool!("integrate_parallel_risch"; expr, var);
    use alkahest_core::integrate::norman::{integrate_parallel_risch, ParallelRischOutcome};
    use alkahest_core::integrate::AntiderivativeVerification;

    let outcome = {
        let pool_ref = expr.pool.borrow(py);
        guard_depth(&pool_ref.inner, expr.id)?;
        let (id, var_id, pool) = (expr.id, var.id, &pool_ref.inner);
        py.detach(|| integrate_parallel_risch(id, var_id, pool))
    };
    let pool_py = expr.pool.clone_ref(py);
    Ok(match outcome {
        ParallelRischOutcome::Solved {
            antiderivative,
            verification,
        } => PyParallelRischResult {
            antiderivative: Some(antiderivative),
            verification: Some(match verification {
                AntiderivativeVerification::Exact => "exact",
                AntiderivativeVerification::Numeric => "numeric",
            }),
            reason: None,
            pool: pool_py,
        },
        ParallelRischOutcome::Declined(reason) => PyParallelRischResult {
            antiderivative: None,
            verification: None,
            reason: Some(reason.to_string()),
            pool: pool_py,
        },
        // `ParallelRischOutcome` is `#[non_exhaustive]`.  Any future variant is
        // treated as a decline here, which is the safe direction: this binding
        // can never invent a stronger claim than the variant it understands.
        other => PyParallelRischResult {
            antiderivative: None,
            verification: None,
            reason: Some(format!("unrecognised outcome: {other:?}")),
            pool: pool_py,
        },
    })
}

#[pyfunction]
#[pyo3(name = "apart")]
fn py_apart(py: Python<'_>, expr: PyRef<PyExpr>, var: PyRef<PyExpr>) -> PyResult<PyExpr> {
    reset_apart_side_conditions();
    same_pool!("apart"; expr, var);
    let pool_py = expr.pool.clone_ref(py);
    let id = {
        let pool = pool_py.borrow(py);
        guard_depth(&pool.inner, expr.id)?;
        // GIL released for the core call; see `py_integrate`. The side
        // conditions are drained below, on this same thread.
        let (id, var_id, pool_ref) = (expr.id, var.id, &pool.inner);
        let out = py.detach(|| core_apart(id, var_id, pool_ref));
        // Capture on both paths: a caller must be able to read the hypotheses
        // of the call that just happened, not of some earlier one.
        capture_apart_side_conditions(&pool.inner);
        out.map_err(apart_error_to_py)?
    };
    Ok(PyExpr { id, pool: pool_py })
}

/// `ResidueError` has an inherent `code()` but does not implement the
/// `AlkahestError` trait, so this cannot go through [`make_structured_err`].
/// It still has to produce an `AlkahestError` subclass carrying `.code`:
/// raising a bare `ValueError` with the code glued into the message made the
/// code unreadable except by string-matching. `AlkahestError` subclasses
/// `ValueError`, so `except ValueError` keeps working.
fn residue_error_to_py(e: ResidueError) -> PyErr {
    Python::attach(|py| {
        coded_error::<PyAlkahestError>(
            py,
            e.code(),
            e.to_string(),
            match e {
                ResidueError::NotRational => {
                    "input must be a rational function of the variable over ℚ"
                }
                ResidueError::ZeroDenominator => "denominator must be non-zero",
                ResidueError::PoleOrderTooHigh { .. } => {
                    "pole order exceeds supported bound; essential singularities are out of scope"
                }
                ResidueError::DivisionByZero => {
                    "division by zero during Laurent coefficient extraction"
                }
            },
        )
    })
}

/// `residue(f, z, point)` was handed a `point` that is not an exact constant.
///
/// `E-RESIDUE-005` is raised only at the Python boundary — the Rust `residue`
/// takes an already-parsed `GaussRat` and cannot reach this state — so it is
/// deliberately absent from `alkahest-core`'s `REGISTRY`, on the same footing
/// as `E-SMT-001`/`E-SMT-003`/`E-SMT-004` in `alkahest/smt.py` and
/// `E-BATCH-001` in `alkahest/_batch.py`.
fn residue_point_error(py: Python<'_>, point: &Bound<'_, PyAny>) -> PyErr {
    coded_error::<PyAlkahestError>(
        py,
        "E-RESIDUE-005",
        format!(
            "residue: the point must be an exact constant in ℚ(i), got {}",
            py_type_name(point)
        ),
        "pass an int, a fractions.Fraction, a complex with integral parts, or a \
         (re, im) pair of rationals. A symbolic Expr is not accepted — residue \
         evaluates at one point, so substitute a value first",
    )
}
fn rational_from_py(ob: &Bound<'_, PyAny>) -> PyResult<Rational> {
    if let Ok(i) = ob.extract::<i64>() {
        return Ok(Rational::from(i));
    }
    exact_binding(ob)
}
fn parse_gauss_point(ob: &Bound<'_, PyAny>) -> PyResult<GaussRat> {
    if let Ok(t) = ob.cast::<PyTuple>() {
        if t.len() == 2 {
            return Ok(GaussRat::from_re_im(
                rational_from_py(&t.get_item(0)?)?,
                rational_from_py(&t.get_item(1)?)?,
            ));
        }
    }
    if let Ok(c) = ob.cast::<PyComplex>() {
        let (re, im) = (c.real(), c.imag());
        // Integral parts only, converted exactly: `re as i64` saturated at
        // ±2⁶³, so `complex(1e19, 0)` named a different point. Every finite
        // f64 is a dyadic rational, so `from_f64` is exact; non-finite parts
        // fail `fract() == 0.0` and fall through to the error below.
        if re.fract() == 0.0 && im.fract() == 0.0 {
            if let (Some(re), Some(im)) = (Rational::from_f64(re), Rational::from_f64(im)) {
                return Ok(GaussRat::from_re_im(re, im));
            }
        }
    }
    Ok(GaussRat::from_re_im(
        rational_from_py(ob)?,
        Rational::from(0),
    ))
}
fn try_complex_binding(ob: &Bound<'_, PyAny>) -> Option<ComplexF64> {
    if let Some(v) = try_strict_complex_binding(ob) {
        return Some(v);
    }
    // Real scalars are valid only when the caller already selected complex mode.
    if let Ok(x) = ob.extract::<f64>() {
        return Some(ComplexF64::new(x, 0.0));
    }
    if let Ok(x) = ob.extract::<i64>() {
        return Some(ComplexF64::new(x as f64, 0.0));
    }
    None
}

/// True complex values that should trigger auto-mode complex evaluation.
/// Deliberately excludes reals/`Fraction` (those extract as `f64`) so auto
/// mode still prefers exact rational / f64 backends.
fn try_strict_complex_binding(ob: &Bound<'_, PyAny>) -> Option<ComplexF64> {
    if let Ok(c) = ob.cast::<PyComplex>() {
        return Some(ComplexF64::new(c.real(), c.imag()));
    }
    if let Ok(t) = ob.cast::<PyTuple>() {
        if t.len() == 2 {
            let re: f64 = t.get_item(0).ok()?.extract().ok()?;
            let im: f64 = t.get_item(1).ok()?.extract().ok()?;
            return Some(ComplexF64::new(re, im));
        }
    }
    None
}
#[pyfunction]
#[pyo3(name = "residue")]
fn py_residue(
    py: Python<'_>,
    expr: PyRef<PyExpr>,
    var: PyRef<PyExpr>,
    point: &Bound<'_, PyAny>,
) -> PyResult<PyExpr> {
    same_pool!("residue"; expr, var);
    let pool_py = expr.pool.clone_ref(py);
    let gauss = parse_gauss_point(point).map_err(|_| residue_point_error(py, point))?;
    let id = {
        let pool = pool_py.borrow(py);
        guard_depth(&pool.inner, expr.id)?;
        core_residue(expr.id, var.id, gauss, &pool.inner).map_err(residue_error_to_py)?
    };
    Ok(PyExpr { id, pool: pool_py })
}

fn apart_error_to_py(e: ApartError) -> PyErr {
    pyo3::exceptions::PyValueError::new_err(e.to_string())
}

/// `alkahest.series(expr, var, point, order) -> Series`
///
/// Truncated Taylor / Laurent expansion of *expr* in *var* about *point*, with
/// an explicit ``O(h^order)`` remainder.
///
/// The expansion is **bounded**: it honours an active :class:`alkahest.Budget`
/// and, with none, an internal work ceiling. Coefficients are formed by
/// repeated differentiation without re-simplifying, so an expression whose
/// derivatives do not close (nested radicals, in particular) grows by a
/// constant factor per coefficient and a high order is unreachable rather than
/// slow. Running out of room raises :exc:`alkahest.SeriesError` with code
/// ``E-SERIES-003`` (or :exc:`alkahest.BudgetExceededError` when a budget
/// stopped it) — never a shorter series, which would wear an ``O(·)`` label
/// nothing bounded.
#[pyfunction]
#[pyo3(name = "series")]
fn py_series(
    py: Python<'_>,
    expr: PyRef<PyExpr>,
    var: PyRef<PyExpr>,
    point: &Bound<'_, PyAny>,
    order: u32,
) -> PyResult<PySeries> {
    same_pool!("series"; expr, var);
    let pool_py = expr.pool.clone_ref(py);
    let point_id = coerce_substituent(&pool_py, point, py)?;
    let id = {
        let pool_ref = pool_py.borrow(py);
        guard_depth_all(&pool_ref.inner, &[expr.id, var.id, point_id])?;
        checked_order("series order", order as usize)?;
        // GIL released for the core call, like `limit` and `integrate`: the
        // coefficient loop honours `Budget`, and a `request_cancel()` from
        // another Python thread cannot reach it while this one holds the GIL.
        let (id, var_id, pool) = (expr.id, var.id, &pool_ref.inner);
        py.detach(|| core_series(id, var_id, point_id, order, pool))
            .map_err(series_error_to_py)?
            .expr()
    };
    Ok(PySeries {
        expr: PyExpr { id, pool: pool_py },
    })
}

/// Take a limit, with the GIL **released** for the duration of the core call.
///
/// `limit` is the other budget-honouring engine; see `py_integrate` for why
/// holding the GIL made `request_cancel()` unable to reach a running call, and
/// for the safety argument (identical here — `core_limit` takes `&ExprPool` and
/// no `Python` token, and the budget/work-ceiling state it uses is thread-local
/// to *this* thread, which `detach` does not change).
#[pyfunction]
#[pyo3(name = "limit", signature = (expr, var, point, dir=None, *, continuous=None))]
fn py_limit(
    py: Python<'_>,
    expr: PyRef<PyExpr>,
    var: PyRef<PyExpr>,
    point: PyRef<PyExpr>,
    dir: Option<&str>,
    continuous: Option<Vec<PyRef<PyExpr>>>,
) -> PyResult<PyDerivedResult> {
    same_pool!("limit"; expr, var, point);
    let pool_py = expr.pool.clone_ref(py);
    let d = parse_limit_direction(dir);
    let declared: Vec<ExprId> = continuous
        .as_ref()
        .map(|v| v.iter().map(|e| e.id).collect())
        .unwrap_or_default();
    if let Some(v) = &continuous {
        for e in v {
            if !e.pool.is(&pool_py) {
                return Err(pool_mismatch_err());
            }
        }
    }
    let id = {
        let pool_ref = pool_py.borrow(py);
        guard_depth_all(&pool_ref.inner, &[expr.id, var.id, point.id])?;
        // Bind out of the `PyRef` first: it carries a `Python` marker and so is
        // not `Sync`, but the pool and ids themselves are safe to send.
        let (id, var_id, point_id, pool) = (expr.id, var.id, point.id, &pool_ref.inner);
        let r = py.detach(|| {
            alkahest_core::calculus::limit_with_continuous(id, var_id, point_id, d, &declared, pool)
        });
        // An expression with a denominator that is identically zero —
        // `sin(x)/(x + 2x - 3x)` — is undefined at every point, so the core
        // refuses it before any rule runs. Say *why*, with the same error
        // `simplify` raises for it, rather than "no rule applies".
        if r.is_err() {
            let undefined = py.detach(|| {
                alkahest_core::find_division_by_zero(core_simplify(id, pool).value, pool).is_some()
            });
            if undefined {
                let shown = pool.display(id).to_string();
                return Err(division_by_zero_error(
                    py,
                    format!("division by zero: a denominator of {shown} simplifies to 0, so it has no limit"),
                ));
            }
        }
        r.map_err(|e| match e {
            alkahest_core::calculus::OpaqueLimitError::Limit(e) => limit_error_to_py(e),
            alkahest_core::calculus::OpaqueLimitError::Refused(r) => Python::attach(|py| {
                let exc_type = py.get_type::<PyLimitError>();
                make_structured_err(py, &exc_type, &r)
            }),
        })?
    };
    // Limits have no rewrite log today; the Tendsto emitter looks at the
    // original expression, variable, and computed value instead.
    let derived = DerivedExpr::new(id);
    let mut result = make_derived_result(py, derived, pool_py, None);
    result.tendsto_input = Some((expr.id, var.id, id));
    Ok(result)
}

// ===========================================================================
// Experimental calculus / ODE / transform surface (PyO3 bindings, PRs #152–#161)
//
// Exposed via `alkahest.experimental`. Conversions follow the integrate/apart
// idiom: borrow the input `Expr`'s pool, call the core routine, and wrap the
// resulting `ExprId`s back into `Expr` against the same pool.
// ===========================================================================

/// Convert a rug `Rational` into a Python `int` (when integral) or
/// `fractions.Fraction` (otherwise), so Fps coefficients are exact in Python.
fn rational_to_py(py: Python<'_>, r: &Rational) -> PyResult<Py<PyAny>> {
    bigint::rational_to_py(py, r)
}

// Every one of these flattened to a bare `ValueError` carrying only
// `e.to_string()` until 3.10 — no `.code`, no `.remediation`, no `.span`. A
// caller could not tell "this Laplace transform's causality hypothesis is
// refuted" from "this integrand is not in the table yet" without matching on
// English prose, and those two call for opposite next steps. All eight now go
// through `make_structured_err` like the rest of the library.
//
// `PyAlkahestError` subclasses `ValueError`, so `except ValueError` around any
// of these keeps working unchanged.

fn dsolve_error_to_py(e: CoreDsolveError) -> PyErr {
    // E-ODE-010..014: the same prefix, and so the same class, as `OdeError`.
    Python::attach(|py| {
        let exc_type = py.get_type::<PyOdeError>();
        make_structured_err(py, &exc_type, &e)
    })
}

fn laplace_error_to_py(e: CoreLaplaceError) -> PyErr {
    Python::attach(|py| {
        let exc_type = py.get_type::<PyTransformError>();
        make_structured_err(py, &exc_type, &e)
    })
}

fn fourier_error_to_py(e: CoreFourierError) -> PyErr {
    Python::attach(|py| {
        let exc_type = py.get_type::<PyTransformError>();
        make_structured_err(py, &exc_type, &e)
    })
}

fn ztransform_error_to_py(e: CoreZTransformError) -> PyErr {
    Python::attach(|py| {
        let exc_type = py.get_type::<PyTransformError>();
        make_structured_err(py, &exc_type, &e)
    })
}

fn asymptotic_error_to_py(e: CoreAsymptoticError) -> PyErr {
    Python::attach(|py| {
        let exc_type = py.get_type::<PyAsymptoticError>();
        make_structured_err(py, &exc_type, &e)
    })
}

fn series_solve_error_to_py(e: CoreSeriesSolveError) -> PyErr {
    // E-ODE-040..045 — see the note on `SeriesError::code` for why this block
    // moved off 020..025, which `NumericOdeError` already owned.
    Python::attach(|py| {
        let exc_type = py.get_type::<PyOdeError>();
        make_structured_err(py, &exc_type, &e)
    })
}

fn fps_error_to_py(e: CoreFpsError) -> PyErr {
    Python::attach(|py| {
        let exc_type = py.get_type::<PyFpsError>();
        make_structured_err(py, &exc_type, &e)
    })
}

/// `experimental.dsolve(equation, x, y, [y', y'', …], assumptions=None)` —
/// solve a scalar ODE.
///
/// `equation` is interpreted as `equation = 0`, written in terms of the
/// independent variable `x`, the unknown `y`, and the derivative symbols
/// `derivs` (`derivs[0] = y'`, …). Returns a list of solution dicts with keys
/// `y_of_x` (the `Expr` for `y(x)`), `constants` (list of `Expr`), `method`,
/// `side_conditions` (list of `str`) and `notes` (list of `str`),
/// `verification`, and — for first-order classes that can answer implicitly —
/// `form` and `implicit_relation`.
///
/// `verification` says how the answer was established: `"symbolic"` when its
/// residual (the equation with the answer substituted) simplifies to `0` — a
/// proof modulo the simplifier's rewrite rules — and `"sampled"` when it does
/// not, and the answer was accepted because sampled residuals vanish — strong
/// numerical evidence, not a proof.
/// (Parametric answers, below, carry no `verification` key.)
///
/// `form` is `"explicit"` or `"implicit"`. A separable or exact equation often
/// has no closed form for `y`; the answer is then the relation
/// `implicit_relation == 0`, satisfied by every solution curve, and `y_of_x`
/// is `None`. Reading `y_of_x` without checking `form` therefore cannot
/// mistake a relation for a solution. Explicit answers keep exactly the keys
/// and values they had before `form` existed.
///
/// A first-order Lagrange (d'Alembert) equation `y = x*f(y') + g(y')` that no
/// explicit or implicit class solves is answered in **parametric** form:
/// `form` is `"parametric"`, `y_of_x` and `implicit_relation` are `None`, and
/// the curve is `x = x_of_p`, `y = y_of_p` in the parameter `parameter`
/// (the slope `y'`). `singular_solutions` lists the verified singular lines
/// `y(x)`. Both the curve and the lines are verified before they are returned.
///
/// The coefficients may be symbolic: `y'' + 2*z*w*y' + w**2*y = 0` returns the
/// uniform two-exponential form. Its discriminant's sign is parameter
/// dependent, so the family it returns is the general solution only where the
/// characteristic roots are distinct — `side_conditions` carries that
/// condition and `notes` names the repeated-root case it excludes. Both are
/// empty when nothing was assumed. Passing `assumptions` (an
/// :class:`Assumptions` context stating e.g. the discriminant is non-zero, or
/// negative) settles the branch and empties them.
#[pyfunction]
#[pyo3(name = "dsolve", signature = (equation, x, y, derivs=None, assumptions=None))]
fn py_dsolve(
    py: Python<'_>,
    equation: PyRef<PyExpr>,
    x: PyRef<PyExpr>,
    y: PyRef<PyExpr>,
    derivs: Option<Vec<PyExpr>>,
    assumptions: Option<PyRef<PyAssumptions>>,
) -> PyResult<Py<PyAny>> {
    let derivs_given = derivs.is_some();
    let derivs = derivs.unwrap_or_default();
    same_pool!("dsolve"; equation, x, y, derivs);
    if let Some(ref a) = assumptions {
        if !a.pool.is(&equation.pool) {
            return Err(pool_mismatch_err());
        }
    }
    let pool_py = equation.pool.clone_ref(py);
    let empty = CoreAssumptionContext::new();
    // `y` given as the applied function `y(x)` and no derivative symbols: the
    // equation is written with `y(x)` and `Derivative(y(x), x, …)`.  Replace
    // them by symbols for the solver and map an implicit answer back.
    let mut back: HashMap<ExprId, ExprId> = HashMap::new();
    let (report, input) = {
        let pool = pool_py.borrow(py);
        let input = if derivs_given {
            CoreOdeInput {
                x: x.id,
                y: y.id,
                derivs: derivs.iter().map(|e| e.id).collect(),
                equation: equation.id,
            }
        } else {
            guard_depth_all(&pool.inner, &[equation.id])?;
            dsolve_input_from_applied(equation.id, x.id, y.id, &pool.inner, &mut back)?
        };
        guard_depth_all(&pool.inner, &[input.equation, input.x, input.y])?;
        guard_depth_all(&pool.inner, &input.derivs)?;
        let ctx = assumptions.as_ref().map_or(&empty, |a| &a.inner);
        match core_dsolve_with(&input, ctx, &pool.inner) {
            Ok(r) => (r, input),
            // Lagrange's equation has a parametric general solution only;
            // offer it when no explicit/implicit class answered.
            Err(e) if input.derivs.len() == 1 => {
                match core_dsolve_parametric(&input, &pool.inner) {
                    Ok(rep) => {
                        drop(pool);
                        return parametric_to_py(py, &pool_py, rep);
                    }
                    Err(_) => return Err(dsolve_error_to_py(e)),
                }
            }
            Err(e) => return Err(dsolve_error_to_py(e)),
        }
    };
    let pool = pool_py.borrow(py);
    let conditions: Vec<String> = report
        .side_conditions
        .iter()
        .map(|c| render_side_condition_or_depth(&pool.inner, c))
        .collect();
    let verification: Vec<&'static str> = report
        .branches
        .iter()
        .map(|b| match b.proof(&input, &pool.inner) {
            alkahest_core::ode::dsolve::DsolveProof::Symbolic => "symbolic",
            // `Sampled`, and any stronger certificate added later: reporting
            // less than was established is the safe direction.
            _ => "sampled",
        })
        .collect();
    drop(pool);
    let out = PyList::empty(py);
    for (sol, verification) in report.branches.into_iter().zip(verification) {
        let d = PyDict::new(py);
        let wrap = |id| {
            PyExpr {
                id,
                pool: pool_py.clone_ref(py),
            }
            .to_py_any(py)
        };
        d.set_item("y_of_x", sol.y_of_x().map(wrap))?;
        d.set_item(
            "implicit_relation",
            sol.implicit_relation().map(|r| {
                if back.is_empty() {
                    wrap(r)
                } else {
                    let pool = pool_py.borrow(py);
                    wrap(core_subs(r, &back, &pool.inner))
                }
            }),
        )?;
        d.set_item(
            "form",
            if sol.is_explicit() {
                "explicit"
            } else {
                "implicit"
            },
        )?;
        let consts = PyList::empty(py);
        for c in sol.constants {
            consts.append(
                PyExpr {
                    id: c,
                    pool: pool_py.clone_ref(py),
                }
                .into_py_any(py)?,
            )?;
        }
        d.set_item("constants", consts)?;
        d.set_item("method", sol.method)?;
        d.set_item("verification", verification)?;
        d.set_item("side_conditions", conditions.clone())?;
        d.set_item("notes", report.notes.clone())?;
        out.append(d)?;
    }
    out.into_py_any(py)
}

/// The `dsolve` result list for a parametric (Lagrange) answer.
fn parametric_to_py(
    py: Python<'_>,
    pool_py: &Py<PyExprPool>,
    rep: alkahest_core::ode::dsolve::ParametricReport,
) -> PyResult<Py<PyAny>> {
    let wrap = |id| {
        PyExpr {
            id,
            pool: pool_py.clone_ref(py),
        }
        .into_py_any(py)
    };
    let singular = PyList::empty(py);
    for s in &rep.singular {
        singular.append(wrap(*s)?)?;
    }
    let out = PyList::empty(py);
    for br in rep.branches {
        let d = PyDict::new(py);
        d.set_item("y_of_x", py.None())?;
        d.set_item("implicit_relation", py.None())?;
        d.set_item("form", "parametric")?;
        d.set_item("parameter", wrap(br.parameter)?)?;
        d.set_item("x_of_p", wrap(br.x_of_p)?)?;
        d.set_item("y_of_p", wrap(br.y_of_p)?)?;
        let consts = PyList::empty(py);
        for c in br.constants {
            consts.append(wrap(c)?)?;
        }
        d.set_item("constants", consts)?;
        d.set_item("method", br.method)?;
        d.set_item("singular_solutions", singular.clone())?;
        d.set_item("side_conditions", Vec::<String>::new())?;
        d.set_item("notes", Vec::<String>::new())?;
        out.append(d)?;
    }
    out.into_py_any(py)
}

/// `experimental.dsolve_certificate(equation, x, y, derivs, y_of_x, native=False)`
/// — a Lean certificate that `y = y_of_x` solves `equation = 0`.
///
/// `equation`, `x`, `y` and `derivs` follow :func:`dsolve`'s symbol
/// convention (`derivs[k]` is `y⁽ᵏ⁺¹⁾`). The certificate is checked by the
/// reflective ``Alkahest.Kernel`` library: on an explicit domain it states
/// that each listed derivative of the solution is the derivative of the one
/// before (``HasDerivAt``) and that the equation with them substituted is
/// identically zero. Free constants (``C1``, …) are universally quantified.
/// ``native=True`` closes it with ``native_decide`` instead of
/// ``decide +kernel`` (a larger trusted base). Returns a dict with
/// ``certificate`` (``str`` or ``None``), ``path`` (``"kernel"``,
/// ``"kernel_native"`` or ``None``) and ``detail`` (the withheld reason).
#[pyfunction]
#[pyo3(
    name = "dsolve_certificate",
    signature = (equation, x, y, derivs, y_of_x, native=false)
)]
fn py_dsolve_certificate<'py>(
    py: Python<'py>,
    equation: PyRef<PyExpr>,
    x: PyRef<PyExpr>,
    y: PyRef<PyExpr>,
    derivs: Vec<PyExpr>,
    y_of_x: PyRef<PyExpr>,
    native: bool,
) -> PyResult<Bound<'py, PyDict>> {
    same_pool!("dsolve_certificate"; equation, x, y, derivs, y_of_x);
    let pool_py = equation.pool.clone_ref(py);
    let pool = pool_py.borrow(py);
    let ids: Vec<ExprId> = derivs.iter().map(|e| e.id).collect();
    let (mode, path) = if native {
        (alkahest_core::KernelCheckMode::Native, "kernel_native")
    } else {
        (alkahest_core::KernelCheckMode::Kernel, "kernel")
    };
    let r = alkahest_core::emit_ode_solution_kernel_cert(
        equation.id,
        x.id,
        y.id,
        &ids,
        y_of_x.id,
        &pool.inner,
        mode,
    );
    let out = PyDict::new(py);
    match r {
        Ok(src) => {
            out.set_item("certificate", src)?;
            out.set_item("path", path)?;
            out.set_item("detail", py.None())?;
        }
        Err(e) => {
            out.set_item("certificate", py.None())?;
            out.set_item("path", py.None())?;
            out.set_item("detail", e)?;
        }
    }
    Ok(out)
}

/// `_pde_kernel_certificate(operator, solution, coords, u, lap, grad, native=False)`
/// — a Lean certificate (reflective ``Alkahest.Kernel.Pde``) that the PDE
/// operator, written in the jet symbols ``u``, ``lap`` and ``grad`` and the
/// coordinates, vanishes on the jet of ``solution`` everywhere. Returns a dict
/// with ``certificate`` (``str`` or ``None``), ``path`` and ``detail`` (the
/// withheld reason). Used by ``alkahest.fex.finalize``.
#[pyfunction]
#[pyo3(
    name = "_pde_kernel_certificate",
    signature = (operator, solution, coords, u, lap, grad, native=false)
)]
#[allow(clippy::too_many_arguments)]
fn py_pde_kernel_certificate<'py>(
    py: Python<'py>,
    operator: PyRef<PyExpr>,
    solution: PyRef<PyExpr>,
    coords: Vec<PyExpr>,
    u: PyRef<PyExpr>,
    lap: PyRef<PyExpr>,
    grad: Vec<PyExpr>,
    native: bool,
) -> PyResult<Bound<'py, PyDict>> {
    same_pool!("_pde_kernel_certificate"; operator, solution, coords, u, lap, grad);
    let pool_py = operator.pool.clone_ref(py);
    let pool = pool_py.borrow(py);
    let cs: Vec<ExprId> = coords.iter().map(|e| e.id).collect();
    let gs: Vec<ExprId> = grad.iter().map(|e| e.id).collect();
    let (mode, path) = if native {
        (alkahest_core::KernelCheckMode::Native, "kernel_native")
    } else {
        (alkahest_core::KernelCheckMode::Kernel, "kernel")
    };
    let r = alkahest_core::emit_pde_kernel_cert(
        operator.id,
        solution.id,
        &cs,
        u.id,
        lap.id,
        &gs,
        &pool.inner,
        mode,
    );
    let out = PyDict::new(py);
    match r {
        Ok(src) => {
            out.set_item("certificate", src)?;
            out.set_item("path", path)?;
            out.set_item("detail", py.None())?;
        }
        Err(e) => {
            out.set_item("certificate", py.None())?;
            out.set_item("path", py.None())?;
            out.set_item("detail", e)?;
        }
    }
    Ok(out)
}

/// `dsolve` input for an equation written with the applied function `y(x)`
/// and its derivatives: each `y⁽ᵏ⁾(x)` becomes a symbol, `back` receives the
/// inverse map.  Refuses (`E-DIFF-005`/`E-DIFF-007`) a `y` that is not an
/// undefined function of `x` alone, and (`ValueError`) an equation without a
/// derivative of `y`.
fn dsolve_input_from_applied(
    equation: ExprId,
    x: ExprId,
    y: ExprId,
    pool: &ExprPool,
    back: &mut HashMap<ExprId, ExprId>,
) -> PyResult<CoreOdeInput> {
    if alkahest_core::diff::undefined::derivative_parts(y, pool).is_some()
        || !matches!(pool.get(y), ExprData::Func { .. })
    {
        return Err(PyValueError::new_err(
            "dsolve: pass `derivs` (the derivative symbols), or give `y` as the applied \
             function y(x) and write the equation with diff(y, x)",
        ));
    }
    let (eqs, table) =
        alkahest_core::diff::functions_to_symbols(&[equation], &[y], x, Domain::Real, pool)
            .map_err(undefined_error_to_py)?;
    let order = table.iter().map(|e| e.order).max().unwrap_or(0);
    if order == 0 {
        return Err(PyValueError::new_err(
            "dsolve: the equation contains no derivative of y(x)",
        ));
    }
    let mut taken: Vec<String> = Vec::new();
    for e in &table {
        if let ExprData::Symbol { name, .. } = pool.get(e.symbol) {
            taken.push(name);
        }
    }
    let mut ysym = None;
    let mut derivs = vec![None; order as usize];
    for e in &table {
        back.insert(e.symbol, e.node);
        if e.order == 0 {
            ysym = Some(e.symbol);
        } else {
            derivs[e.order as usize - 1] = Some(e.symbol);
        }
    }
    // An order absent from the equation (y'' + y = 0 has no y') still needs a
    // symbol of its own.
    let derivs: Vec<ExprId> = derivs
        .into_iter()
        .enumerate()
        .map(|(i, d)| {
            d.unwrap_or_else(|| {
                let mut name = format!("__alkahest_dsolve_d{}", i + 1);
                while taken.contains(&name) {
                    name.push('_');
                }
                pool.symbol(name, Domain::Real)
            })
        })
        .collect();
    Ok(CoreOdeInput {
        x,
        y: ysym.expect("functions_to_symbols always maps order 0"),
        derivs,
        equation: eqs[0],
    })
}

fn dsolve_system_error_to_py(e: CoreDsolveSystemError) -> PyErr {
    // E-ODE-030..034, alongside `dsolve_error_to_py` — same prefix, same class.
    Python::attach(|py| {
        let exc_type = py.get_type::<PyOdeError>();
        make_structured_err(py, &exc_type, &e)
    })
}

/// `experimental.dsolve_system(ode, assumptions=None, *, functions=None, t=None,
/// real_form=True)` — solve a linear constant-coefficient system
/// `y' = A·y + f(t)` in closed form.
///
/// `ode` is an :class:`alkahest.ODE`, i.e. `d(state_vars)/dt = rhs`, **or** a
/// list of equations written with applied functions — `y(t)` and
/// `diff(y(t), t)` (each read as `= 0`) — together with `functions=[y(t), …]`
/// and the independent variable `t`.  A first/second/higher-order *system* of
/// linear equations is reduced to first order by solving for the highest
/// derivatives (:meth:`ODE.from_equations`); a singular leading coefficient
/// matrix (a DAE) is refused (`E-ODE-030`) and a symbolic one reports
/// `det ≠ 0` in `side_conditions`.  The result then also carries
/// `"functions"`: `{y(t): closed form, y'(t): closed form, …}` for every
/// function and derivative below the highest order, in terms of `t` and the
/// constants (the highest derivative is `diff` of the last entry).
///
/// Each right-hand side must be affine in the state variables with
/// coefficients free of the time variable; the coefficients themselves may be
/// symbolic.
///
/// `real_form` (default `True`) writes the closed form for a real system with
/// `cos`/`sin`/`cosh`/`sinh` instead of `exp(I·…)` or `√(negative)`, but only
/// where the imaginary part is *proved* zero (:func:`to_real_form`'s rule);
/// `real_form=False` returns the raw complex-exponential form.
///
/// Returns a dict with keys `state_vars` (list of `Expr`), `y_of_t` (list of
/// `Expr`, aligned with `state_vars`), `constants` (list of `Expr`),
/// `fundamental_matrix` (list of rows of `Expr`, the entries of `e^{At}`),
/// `method` (`str`), `side_conditions` (list of `str`) and `notes` (list of
/// `str`).
///
/// Raises `OdeError` (a `ValueError` subclass) when the system is not linear
/// (`E-ODE-030`), has a time-dependent coefficient (`E-ODE-031`), has no
/// closed-form spectrum (`E-ODE-032`), has a forcing term whose required
/// integral is not elementary (`E-ODE-033`), or produced a candidate that
/// failed the substitution gate (`E-ODE-034`). It never returns an unverified
/// solution.
///
/// The two-compartment pharmacokinetic model
/// `x' = -ka*x`, `y' = ka*x - ke*y` solves with symbolic `ka`, `ke`; because
/// `ka = ke` makes the returned expression divide by zero, that case appears in
/// `side_conditions` rather than being assumed away.
#[pyfunction]
#[pyo3(name = "dsolve_system", signature = (ode, assumptions=None, *, functions=None, t=None, real_form=true))]
fn py_dsolve_system(
    py: Python<'_>,
    ode: &Bound<'_, PyAny>,
    assumptions: Option<PyRef<PyAssumptions>>,
    functions: Option<Vec<PyRef<PyExpr>>>,
    t: Option<PyRef<PyExpr>>,
    real_form: bool,
) -> PyResult<Py<PyAny>> {
    // Either an `ODE`, or equations in `y(t)` form plus `functions` and `t`.
    let (core_ode, pool_py, eq_system) = if let Ok(o) = ode.extract::<PyRef<PyODE>>() {
        (o.inner.clone(), o.pool.clone_ref(py), None)
    } else {
        let eqs: Vec<PyRef<PyExpr>> = match ode.extract::<Vec<PyRef<PyExpr>>>() {
            Ok(v) => v,
            Err(_) => vec![ode.extract::<PyRef<PyExpr>>().map_err(|_| {
                PyValueError::new_err(
                    "dsolve_system: expected an ODE or a list of equations written with y(t)",
                )
            })?],
        };
        let (Some(functions), Some(t)) = (functions.as_ref(), t.as_ref()) else {
            return Err(PyValueError::new_err(
                "dsolve_system: equations need `functions=[y(t), …]` and `t=` (the independent \
                 variable)",
            ));
        };
        for e in eqs.iter().chain(functions.iter()) {
            if !e.pool.is(&t.pool) {
                return Err(pool_mismatch_err());
            }
        }
        let pool_py = t.pool.clone_ref(py);
        let sys = {
            let pool = pool_py.borrow(py);
            let eq_ids: Vec<ExprId> = eqs.iter().map(|e| e.id).collect();
            let fn_ids: Vec<ExprId> = functions.iter().map(|e| e.id).collect();
            guard_depth_all(&pool.inner, &eq_ids)?;
            alkahest_core::experimental::ode_from_equations(&eq_ids, &fn_ids, t.id, &pool.inner)
                .map_err(|e| {
                    let exc_type = py.get_type::<PyOdeError>();
                    make_structured_err(py, &exc_type, &e)
                })?
        };
        (sys.ode.clone(), pool_py, Some(sys))
    };
    if let Some(ref a) = assumptions {
        if !a.pool.is(&pool_py) {
            return Err(pool_mismatch_err());
        }
    }
    let empty = CoreAssumptionContext::new();
    let (sol, conditions) = {
        let pool = pool_py.borrow(py);
        let ctx = assumptions.as_ref().map_or(&empty, |a| &a.inner);
        let sol =
            alkahest_core::experimental::dsolve_system_opts(&core_ode, ctx, real_form, &pool.inner)
                .map_err(dsolve_system_error_to_py)?;
        let mut conditions: Vec<String> = Vec::new();
        if let Some(sys) = &eq_system {
            for c in &sys.side_conditions {
                conditions.push(render_side_condition_or_depth(&pool.inner, c));
            }
        }
        for c in &sol.side_conditions {
            conditions.push(render_side_condition_or_depth(&pool.inner, c));
        }
        (sol, conditions)
    };
    let wrap = |id: ExprId| {
        PyExpr {
            id,
            pool: pool_py.clone_ref(py),
        }
        .to_py_any(py)
    };
    let d = PyDict::new(py);
    let states = PyList::empty(py);
    for v in &sol.state_vars {
        states.append(wrap(*v))?;
    }
    d.set_item("state_vars", states)?;
    let ys = PyList::empty(py);
    for e in &sol.y_of_t {
        ys.append(wrap(*e))?;
    }
    d.set_item("y_of_t", ys)?;
    let consts = PyList::empty(py);
    for c in &sol.constants {
        consts.append(wrap(*c))?;
    }
    d.set_item("constants", consts)?;
    let phi = PyList::empty(py);
    for row in &sol.fundamental_matrix {
        let r = PyList::empty(py);
        for e in row {
            r.append(wrap(*e))?;
        }
        phi.append(r)?;
    }
    d.set_item("fundamental_matrix", phi)?;
    if let Some(sys) = &eq_system {
        let fm = PyDict::new(py);
        for entry in &sys.table {
            if let Some(pos) = sol.state_vars.iter().position(|&v| v == entry.symbol) {
                fm.set_item(wrap(entry.node), wrap(sol.y_of_t[pos]))?;
            }
        }
        d.set_item("functions", fm)?;
    }
    d.set_item("method", sol.method)?;
    d.set_item("side_conditions", conditions)?;
    d.set_item("notes", sol.notes)?;
    d.into_py_any(py)
}

// ---------------------------------------------------------------------------
// Numeric ODE integrators (experimental, Phase 16b)
// ---------------------------------------------------------------------------

/// Convert a [`CoreNumericOdeError`] to a Python exception.
fn numeric_ode_error_to_py(e: CoreNumericOdeError) -> PyErr {
    Python::attach(|py| {
        let exc_type = py.get_type::<PyOdeError>();
        make_structured_err(py, &exc_type, &e)
    })
}

/// Sampled ODE trajectory returned by :func:`ode_integrate_rk4` and
/// :func:`ode_integrate_rk45`.
///
/// Attributes
/// ----------
/// t : list[float]
///     Time points (length = number of accepted steps + 1, including ``t_start``).
/// y : list[list[float]]
///     State values at each time point.  ``y[i][j]`` is the value of state
///     variable ``j`` at time ``t[i]``.
///
/// Methods
/// -------
/// t_final() → float | None
///     The last time point.
/// y_final() → list[float] | None
///     The state vector at the last time point.
#[pyclass(name = "OdeTrajectory")]
struct PyOdeTrajectory {
    inner: CoreOdeTrajectory,
}

#[pymethods]
impl PyOdeTrajectory {
    #[getter]
    fn t(&self, py: Python<'_>) -> Py<PyAny> {
        crate::pylist(py, &self.inner.t).to_py_any(py)
    }

    #[getter]
    fn y(&self, py: Python<'_>) -> Py<PyAny> {
        let rows: Vec<Py<PyAny>> = self
            .inner
            .y
            .iter()
            .map(|row| crate::pylist(py, row).to_py_any(py))
            .collect();
        crate::pylist(py, rows).to_py_any(py)
    }

    /// The final time point, or ``None`` for an empty trajectory.
    #[getter]
    fn t_final(&self) -> Option<f64> {
        self.inner.t_final()
    }

    fn y_final(&self, py: Python<'_>) -> Option<Py<PyAny>> {
        self.inner
            .y_final()
            .map(|v| crate::pylist(py, v).to_py_any(py))
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "OdeTrajectory(steps={}, t_final={:?})",
            self.inner.len(),
            self.inner.t_final()
        )
    }
}

/// ``experimental.ode_integrate_rk4(ode, y0, t_start, t_end, h, max_steps)``
///
/// Integrate a first-order ODE system using the classical 4th-order fixed-step
/// Runge–Kutta method.
///
/// Parameters
/// ----------
/// ode : ODE
///     First-order system ``dy/dt = f(t, y)`` built with :class:`alkahest.ODE`.
/// y0 : list[float]
///     Initial conditions; one value per state variable.
/// t_start : float
///     Start of the integration interval.
/// t_end : float
///     End of the integration interval; must satisfy ``t_end > t_start``.
/// h : float, optional
///     Fixed step size (default ``0.01``).
/// max_steps : int, optional
///     Maximum number of steps (default ``1_000_000``).
///
/// Returns
/// -------
/// OdeTrajectory
///     Sampled trajectory with ``.t`` and ``.y`` arrays.
///
/// Raises
/// ------
/// OdeError
///     On any integration failure (non-finite value, max steps exceeded, etc.).
///
/// Example::
///
///     import alkahest as A
///     from alkahest import experimental as ex
///     p = A.ExprPool()
///     t, y = p.symbol("t"), p.symbol("y")
///     ode = A.ODE([y], [y], t)   # dy/dt = y
///     traj = ex.ode_integrate_rk4(ode, [1.0], 0.0, 1.0, h=0.001)
///     import math
///     assert abs(traj.y_final()[0] - math.e) < 1e-6
#[pyfunction]
#[pyo3(name = "ode_integrate_rk4", signature = (ode, y0, t_start, t_end, h=0.01, max_steps=1_000_000))]
fn py_ode_integrate_rk4(
    py: Python<'_>,
    ode: PyRef<PyODE>,
    y0: Vec<f64>,
    t_start: f64,
    t_end: f64,
    h: f64,
    max_steps: usize,
) -> PyResult<PyOdeTrajectory> {
    let opts = CoreRk4Options { h, max_steps };
    let traj = {
        let pool = ode.pool.borrow(py);
        core_integrate_rk4(&ode.inner, &y0, t_start, t_end, &opts, &pool.inner)
            .map_err(numeric_ode_error_to_py)?
    };
    Ok(PyOdeTrajectory { inner: traj })
}

/// ``experimental.ode_integrate_rk45(ode, y0, t_start, t_end, ...)``
///
/// Integrate a first-order ODE system using the adaptive Dormand–Prince
/// RK4(5) method with automatic step-size control.
///
/// Parameters
/// ----------
/// ode : ODE
///     First-order system ``dy/dt = f(t, y)`` built with :class:`alkahest.ODE`.
/// y0 : list[float]
///     Initial conditions; one value per state variable.
/// t_start : float
///     Start of the integration interval.
/// t_end : float
///     End of the integration interval; must satisfy ``t_end > t_start``.
/// h_init : float, optional
///     Initial step size (default ``0.01``).
/// h_min : float, optional
///     Minimum allowable step size (default ``1e-12``).
/// h_max : float, optional
///     Maximum allowable step size (default ``1.0``).
/// rtol : float, optional
///     Relative tolerance (default ``1e-6``).
/// atol : float, optional
///     Absolute tolerance (default ``1e-9``).
/// max_steps : int, optional
///     Maximum number of accepted steps (default ``1_000_000``).
///
/// Returns
/// -------
/// OdeTrajectory
///     Sampled trajectory with ``.t`` and ``.y`` arrays.
///
/// Raises
/// ------
/// OdeError
///     On any integration failure (step size too small, non-finite value, etc.).
///
/// Example::
///
///     import alkahest as A
///     from alkahest import experimental as ex
///     p = A.ExprPool()
///     t, y = p.symbol("t"), p.symbol("y")
///     ode = A.ODE([y], [y], t)   # dy/dt = y
///     traj = ex.ode_integrate_rk45(ode, [1.0], 0.0, 1.0, rtol=1e-9, atol=1e-12)
///     import math
///     assert abs(traj.y_final()[0] - math.e) < 1e-8
#[pyfunction]
#[pyo3(name = "ode_integrate_rk45", signature = (
    ode, y0, t_start, t_end,
    h_init=0.01, h_min=1e-12, h_max=1.0, rtol=1e-6, atol=1e-9, max_steps=1_000_000
))]
#[allow(clippy::too_many_arguments)]
fn py_ode_integrate_rk45(
    py: Python<'_>,
    ode: PyRef<PyODE>,
    y0: Vec<f64>,
    t_start: f64,
    t_end: f64,
    h_init: f64,
    h_min: f64,
    h_max: f64,
    rtol: f64,
    atol: f64,
    max_steps: usize,
) -> PyResult<PyOdeTrajectory> {
    let opts = CoreRk45Options {
        h_init,
        h_min,
        h_max,
        rtol,
        atol,
        max_steps,
    };
    let traj = {
        let pool = ode.pool.borrow(py);
        core_integrate_rk45(&ode.inner, &y0, t_start, t_end, &opts, &pool.inner)
            .map_err(numeric_ode_error_to_py)?
    };
    Ok(PyOdeTrajectory { inner: traj })
}

/// `experimental.laplace_transform(f, t, s)` → `Expr` for `L{f}(s)`.
///
/// Any hypothesis the table had to assume about a symbolic parameter — the
/// `a ≥ 0` of the unilateral second-shift rule `L{θ(t−a)·g(t−a)} = e^{−a s}G(s)`
/// — is left on :func:`transform_side_conditions`, which describes *this* call
/// whether it succeeded or raised.
#[pyfunction]
#[pyo3(name = "laplace_transform")]
fn py_laplace_transform(
    py: Python<'_>,
    f: PyRef<PyExpr>,
    t: PyRef<PyExpr>,
    s: PyRef<PyExpr>,
) -> PyResult<PyExpr> {
    reset_transform_side_conditions();
    same_pool!("laplace_transform"; f, t, s);
    let pool_py = f.pool.clone_ref(py);
    let id = {
        let pool = pool_py.borrow(py);
        guard_depth_all(&pool.inner, &[f.id, t.id, s.id])?;
        let out = core_laplace(f.id, t.id, s.id, &pool.inner);
        capture_transform_side_conditions(&pool.inner);
        out.map_err(laplace_error_to_py)?
    };
    Ok(PyExpr { id, pool: pool_py })
}

/// `experimental.inverse_laplace_transform(F, s, t)` → `Expr` for `L⁻¹{F}(t)`.
#[pyfunction]
#[pyo3(name = "inverse_laplace_transform")]
fn py_inverse_laplace_transform(
    py: Python<'_>,
    big_f: PyRef<PyExpr>,
    s: PyRef<PyExpr>,
    t: PyRef<PyExpr>,
) -> PyResult<PyExpr> {
    reset_transform_side_conditions();
    same_pool!("inverse_laplace_transform"; big_f, s, t);
    let pool_py = big_f.pool.clone_ref(py);
    let id = {
        let pool = pool_py.borrow(py);
        guard_depth_all(&pool.inner, &[big_f.id, s.id, t.id])?;
        let out = core_ilaplace(big_f.id, s.id, t.id, &pool.inner);
        capture_transform_side_conditions(&pool.inner);
        out.map_err(laplace_error_to_py)?
    };
    Ok(PyExpr { id, pool: pool_py })
}

std::thread_local! {
    static TRANSFORM_SIDE_CONDITIONS: std::cell::RefCell<Vec<String>> =
        const { std::cell::RefCell::new(Vec::new()) };
    static APART_SIDE_CONDITIONS: std::cell::RefCell<Vec<String>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Drain the core channel and render it, so
/// [`py_transform_side_conditions`] describes *this* call whether it succeeded
/// or failed.
fn capture_transform_side_conditions(pool: &alkahest_core::ExprPool) {
    let rendered: Vec<String> = alkahest_core::transform::take_transform_side_conditions()
        .iter()
        .map(|c| render_side_condition_or_depth(pool, c))
        .collect();
    TRANSFORM_SIDE_CONDITIONS.with(|c| *c.borrow_mut() = rendered);
}

/// Empty the rendered transform channel at the start of a call that reports
/// into it, so a call refused before the core runs (an over-deep argument, a
/// pool mismatch) leaves no earlier call's hypotheses readable as its own.
fn reset_transform_side_conditions() {
    TRANSFORM_SIDE_CONDITIONS.with(|c| c.borrow_mut().clear());
}

/// [`reset_transform_side_conditions`] for `apart`.
fn reset_apart_side_conditions() {
    APART_SIDE_CONDITIONS.with(|c| c.borrow_mut().clear());
}

fn capture_apart_side_conditions(pool: &alkahest_core::ExprPool) {
    let rendered: Vec<String> = alkahest_core::poly::take_apart_side_conditions()
        .iter()
        .map(|c| render_side_condition_or_depth(pool, c))
        .collect();
    APART_SIDE_CONDITIONS.with(|c| *c.borrow_mut() = rendered);
}

/// `experimental.transform_side_conditions() -> list[str]`
///
/// The hypotheses the most recent ``laplace_transform`` /
/// ``inverse_laplace_transform`` / ``fourier_transform`` /
/// ``inverse_fourier_transform`` / ``inverse_z_transform`` on this thread
/// **assumed** in order to return the
/// answer it did — one rendered string per condition, e.g. ``"a ≠ 0"``.
///
/// Empty for every input whose coefficients are rational numbers. Non-empty
/// when the answer depends on a fact about a symbolic parameter that the input
/// does not settle::
///
///     L⁻¹{D·ka/((s+ka)(s+ke))} = D·ka·(e^{−ka·t} − e^{−ke·t})/(ke − ka)
///
/// is the Bateman function **for ``ka ≠ ke``**; at ``ka = ke`` it is ``0/0``
/// and the true inverse is ``D·ka·t·e^{−ka·t}``. Likewise the second-order
/// step response ``K/(s² + 2ζωs + ω²)`` is reported with ``ω ≠ 0``,
/// ``ζ ≠ ±1`` and ``ω²(1 − ζ²) > 0`` — the last being the under-damped
/// condition ``|ζ| < 1`` that makes the printed ``sin`` the real answer.
///
/// An empty list means every branch taken was forced by the input, not that
/// none was taken. Reset by each inverse-transform call, so read it before the
/// next one; repeated reads of the same call agree.
#[pyfunction]
#[pyo3(name = "transform_side_conditions")]
fn py_transform_side_conditions() -> Vec<String> {
    TRANSFORM_SIDE_CONDITIONS.with(|c| c.borrow().clone())
}

/// `experimental.apart_side_conditions() -> list[str]`
///
/// The hypotheses the most recent :func:`alkahest.apart` on this thread rests
/// on. Always empty over ℚ — every division there is by a non-zero rational.
///
/// Non-empty when ``apart`` worked over ℚ(params), which it does whenever the
/// input mentions symbols other than the decomposition variable, and divided by
/// something that can vanish: ``apart(1/((s+ka)*(s+ke)), s)`` is the
/// decomposition **for ``ka ≠ ke``**, and is ``0/0`` at ``ka = ke`` where the
/// input is the perfectly ordinary ``1/(s+ka)²``.
///
/// Reset by each ``apart`` call; repeated reads of the same call agree.
#[pyfunction]
#[pyo3(name = "apart_side_conditions")]
fn py_apart_side_conditions() -> Vec<String> {
    APART_SIDE_CONDITIONS.with(|c| c.borrow().clone())
}

/// `experimental.fourier_transform(f, x, xi)` → `Expr` for `F{f}(ξ)` (unitary,
/// ordinary-frequency convention).
#[pyfunction]
#[pyo3(name = "fourier_transform")]
fn py_fourier_transform(
    py: Python<'_>,
    f: PyRef<PyExpr>,
    x: PyRef<PyExpr>,
    xi: PyRef<PyExpr>,
) -> PyResult<PyExpr> {
    reset_transform_side_conditions();
    same_pool!("fourier_transform"; f, x, xi);
    let pool_py = f.pool.clone_ref(py);
    let id = {
        let pool = pool_py.borrow(py);
        guard_depth_all(&pool.inner, &[f.id, x.id, xi.id])?;
        let out = core_fourier_transform(f.id, x.id, xi.id, &pool.inner);
        capture_transform_side_conditions(&pool.inner);
        out.map_err(fourier_error_to_py)?
    };
    Ok(PyExpr { id, pool: pool_py })
}

/// `experimental.inverse_fourier_transform(g, xi, x)` → `Expr` for `F⁻¹{g}(x)`.
#[pyfunction]
#[pyo3(name = "inverse_fourier_transform")]
fn py_inverse_fourier_transform(
    py: Python<'_>,
    g: PyRef<PyExpr>,
    xi: PyRef<PyExpr>,
    x: PyRef<PyExpr>,
) -> PyResult<PyExpr> {
    reset_transform_side_conditions();
    same_pool!("inverse_fourier_transform"; g, xi, x);
    let pool_py = g.pool.clone_ref(py);
    let id = {
        let pool = pool_py.borrow(py);
        guard_depth_all(&pool.inner, &[g.id, xi.id, x.id])?;
        let out = core_ifourier(g.id, xi.id, x.id, &pool.inner);
        capture_transform_side_conditions(&pool.inner);
        out.map_err(fourier_error_to_py)?
    };
    Ok(PyExpr { id, pool: pool_py })
}

/// `experimental.z_transform(a, n, z)` → `Expr` for the unilateral `Z{a[n]}(z)`.
#[pyfunction]
#[pyo3(name = "z_transform")]
fn py_z_transform(
    py: Python<'_>,
    a: PyRef<PyExpr>,
    n: PyRef<PyExpr>,
    z: PyRef<PyExpr>,
) -> PyResult<PyExpr> {
    same_pool!("z_transform"; a, n, z);
    let pool_py = a.pool.clone_ref(py);
    let id = {
        let pool = pool_py.borrow(py);
        guard_depth_all(&pool.inner, &[a.id, n.id, z.id])?;
        core_ztransform(a.id, n.id, z.id, &pool.inner).map_err(ztransform_error_to_py)?
    };
    Ok(PyExpr { id, pool: pool_py })
}

/// `experimental.inverse_z_transform(X, z, n)` → `Expr` for `Z⁻¹{X}[n]`.
#[pyfunction]
#[pyo3(name = "inverse_z_transform")]
fn py_inverse_z_transform(
    py: Python<'_>,
    big_x: PyRef<PyExpr>,
    z: PyRef<PyExpr>,
    n: PyRef<PyExpr>,
) -> PyResult<PyExpr> {
    reset_transform_side_conditions();
    same_pool!("inverse_z_transform"; big_x, z, n);
    let pool_py = big_x.pool.clone_ref(py);
    let id = {
        let pool = pool_py.borrow(py);
        guard_depth_all(&pool.inner, &[big_x.id, z.id, n.id])?;
        let out = core_iztransform(big_x.id, z.id, n.id, &pool.inner);
        capture_transform_side_conditions(&pool.inner);
        out.map_err(ztransform_error_to_py)?
    };
    Ok(PyExpr { id, pool: pool_py })
}

/// `experimental.multilimit(f, x, y, a, b)` — two-variable limit.
///
/// Returns a dict with key `status` in `{"value", "dne", "undecided"}`:
/// - `value`: also `value` (`Expr`);
/// - `dne`: also `path_a` / `path_b`, each a dict with `description` (str),
///   `value` (`Expr`), and `value_numeric` (float);
/// - `undecided`: no further keys.
#[pyfunction]
#[pyo3(name = "multilimit")]
fn py_multilimit(
    py: Python<'_>,
    f: PyRef<PyExpr>,
    x: PyRef<PyExpr>,
    y: PyRef<PyExpr>,
    a: PyRef<PyExpr>,
    b: PyRef<PyExpr>,
) -> PyResult<Py<PyAny>> {
    same_pool!("multilimit"; f, x, y, a, b);
    let pool_py = f.pool.clone_ref(py);
    let result = {
        let pool = pool_py.borrow(py);
        guard_depth_all(&pool.inner, &[f.id, x.id, y.id, a.id, b.id])?;
        core_multilimit(f.id, x.id, y.id, a.id, b.id, &pool.inner)
    };
    let d = PyDict::new(py);
    match result {
        CoreMultiLimit::Value(v) => {
            d.set_item("status", "value")?;
            d.set_item(
                "value",
                PyExpr {
                    id: v,
                    pool: pool_py.clone_ref(py),
                }
                .into_py_any(py)?,
            )?;
        }
        CoreMultiLimit::DoesNotExist { path_a, path_b } => {
            d.set_item("status", "dne")?;
            let mk =
                |w: &alkahest_core::calculus::multilimit::PathWitness| -> PyResult<Py<PyDict>> {
                    let pw = PyDict::new(py);
                    pw.set_item("description", w.description.clone())?;
                    pw.set_item(
                        "value",
                        PyExpr {
                            id: w.value,
                            pool: pool_py.clone_ref(py),
                        }
                        .into_py_any(py)?,
                    )?;
                    pw.set_item("value_numeric", w.value_numeric)?;
                    Ok(pw.into())
                };
            d.set_item("path_a", mk(&path_a)?)?;
            d.set_item("path_b", mk(&path_b)?)?;
        }
        CoreMultiLimit::Undecided => {
            d.set_item("status", "undecided")?;
        }
    }
    d.into_py_any(py)
}

/// `experimental.asymptotic_expand(f, var, n_terms)` — asymptotic expansion at
/// `+∞`, returning a list of term `Expr`s (most significant first).
#[pyfunction]
#[pyo3(name = "asymptotic_expand")]
fn py_asymptotic_expand(
    py: Python<'_>,
    f: PyRef<PyExpr>,
    var: PyRef<PyExpr>,
    n_terms: usize,
) -> PyResult<Py<PyAny>> {
    same_pool!("asymptotic_expand"; f, var);
    let pool_py = f.pool.clone_ref(py);
    let terms = {
        let pool = pool_py.borrow(py);
        guard_depth_all(&pool.inner, &[f.id, var.id])?;
        core_asymptotic_expand(f.id, var.id, n_terms, &pool.inner)
            .map_err(asymptotic_error_to_py)?
            .term_exprs()
    };
    let out = PyList::empty(py);
    for id in terms {
        out.append(
            PyExpr {
                id,
                pool: pool_py.clone_ref(py),
            }
            .into_py_any(py)?,
        )?;
    }
    out.into_py_any(py)
}

/// Convert a [`CorePuiseuxError`] into a Python exception.
///
/// A budget trip raises the same `BudgetExceededError` (`E-BUDGET-*`) every
/// other engine raises rather than `E-SERIES-003`: "raise your budget" and
/// "this expansion does not close" are different problems, and a caller
/// branching on the code should not have to guess which one it hit. Everything
/// else raises `SeriesError`, because this *is* the series engine widened —
/// `except SeriesError` keeps covering both entry points.
fn puiseux_error_to_py(e: CorePuiseuxError) -> PyErr {
    Python::attach(|py| {
        if let CorePuiseuxError::Exhausted(Some(b)) = &e {
            let exc_type = py.get_type::<PyBudgetExceededError>();
            return make_structured_err(py, &exc_type, b);
        }
        let exc_type = py.get_type::<PySeriesError>();
        make_structured_err(py, &exc_type, &e)
    })
}

/// A verified Puiseux expansion — the result of
/// :func:`alkahest.experimental.puiseux_series`.
///
/// Holding one of these means the expansion **was checked** before it was
/// handed over; see :attr:`evidence`. There is no constructor: an unchecked
/// expansion cannot be made to look like a checked one.
#[pyclass(name = "PuiseuxExpansion", module = "alkahest.experimental")]
struct PyPuiseuxExpansion {
    expr_id: ExprId,
    term_exponents: Vec<Rational>,
    term_coeffs: Vec<ExprId>,
    remainder: Rational,
    ramification: u64,
    rungs: usize,
    conclusive_rungs: usize,
    worst_margin: f64,
    power_check_passed: bool,
    pool: Py<PyExprPool>,
}

#[pymethods]
impl PyPuiseuxExpansion {
    /// The expansion as one :class:`~alkahest.Expr`:
    /// ``Σ cₖ·h^eₖ + O(h^order)`` with ``h = var - point``.
    #[getter]
    fn expr(&self, py: Python<'_>) -> PyExpr {
        PyExpr {
            id: self.expr_id,
            pool: self.pool.clone_ref(py),
        }
    }

    /// The ramification index ``e``: every exponent has denominator dividing
    /// it. ``1`` means the expansion is an ordinary Laurent series.
    ///
    /// Computed from the exponents that came out, never read off the input:
    /// ``sqrt(x**2 + x**3)`` contains a square root and has ramification 1.
    #[getter]
    fn ramification(&self) -> u64 {
        self.ramification
    }

    /// ``(exponent, coefficient)`` pairs, ascending in exponent. Exponents are
    /// exact Python ``int`` / :class:`fractions.Fraction`; coefficients are
    /// :class:`~alkahest.Expr`.
    #[getter]
    fn terms(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let out = PyList::empty(py);
        for (e, c) in self.term_exponents.iter().zip(self.term_coeffs.iter()) {
            let pair = PyTuple::new(
                py,
                [
                    rational_to_py(py, e)?,
                    PyExpr {
                        id: *c,
                        pool: self.pool.clone_ref(py),
                    }
                    .into_py_any(py)?,
                ],
            )?;
            out.append(pair)?;
        }
        out.into_py_any(py)
    }

    /// The leading exponent, or ``None`` when the expansion is zero to the
    /// requested order.
    #[getter]
    fn valuation(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        match self.term_exponents.first() {
            Some(e) => Ok(Some(rational_to_py(py, e)?)),
            None => Ok(None),
        }
    }

    /// The exclusive truncation exponent: every omitted term has an exponent at
    /// least this large, so the remainder really is ``O(h^this)``.
    #[getter]
    fn remainder_order(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        rational_to_py(py, &self.remainder)
    }

    /// What was checked before this expansion was released.
    ///
    /// * ``rungs`` — truncations of the series whose residual decay was tested
    ///   (one per prefix, per parameter assignment);
    /// * ``conclusive_rungs`` — how many produced a *measured* decay exponent
    ///   rather than a residual sitting at the floating-point noise floor.
    ///   Always at least 1: an expansion whose rate was never measured is not
    ///   returned;
    /// * ``worst_margin`` — the tightest ``observed − claimed`` decay exponent
    ///   over those rungs;
    /// * ``power_check_passed`` — whether the exact ``S**e`` versus ``f**e``
    ///   comparison applied and agreed. ``False`` means it did not apply, never
    ///   that it disagreed: a disagreement is a refusal.
    #[getter]
    fn evidence(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let d = PyDict::new(py);
        d.set_item("rungs", self.rungs)?;
        d.set_item("conclusive_rungs", self.conclusive_rungs)?;
        d.set_item("worst_margin", self.worst_margin)?;
        d.set_item("power_check_passed", self.power_check_passed)?;
        d.into_py_any(py)
    }

    fn __repr__(&self, py: Python<'_>) -> String {
        let pool = self.pool.borrow(py);
        format!(
            "PuiseuxExpansion({}, ramification={})",
            pool.inner.display(self.expr_id),
            self.ramification
        )
    }
}

/// ``experimental.puiseux_series(expr, var, point, order) -> PuiseuxExpansion``
///
/// Puiseux expansion — a truncated series in **fractional** powers of
/// ``h = var - point``. This is the sibling of :func:`alkahest.series` for the
/// expansions ``Series`` has no representation for: ``sqrt(x)`` has valuation
/// ``1/2``, and :func:`alkahest.series` refuses it with ``E-SERIES-004``.
///
/// Every term with exponent ``< order`` is present and the remainder is
/// ``O(h**order)``.
///
/// **Every returned expansion has been verified**, numerically at several
/// points approaching *point* and — where the shape allows it — exactly, by
/// raising the series to the ramification index and comparing against an
/// independently computed expansion of the same power. An expansion that could
/// not be confirmed raises :exc:`alkahest.SeriesError` with code
/// ``E-SERIES-006`` rather than being returned with a caveat.
///
/// Refuses, with ``E-SERIES-005``:
///
/// * ``log(x)``, ``sqrt(x)*log(x)`` — a logarithm is not a Puiseux series;
///   ``sqrt(x)*log(x)`` needs a Puiseux–log (transseries) representation this
///   engine does not have, and truncating it to ``x**(1/2)`` would be a wrong
///   answer rather than a coarse one;
/// * ``exp(1/x)``, ``sin(1/x)`` — essential singularities;
/// * a ramification index past the largest one an expansion can be *checked*
///   at (see ``alkahest_cas::experimental::MAX_RAMIFICATION``).
///
/// Example::
///
///     >>> from alkahest import ExprPool, sin, sqrt
///     >>> from alkahest.experimental import puiseux_series
///     >>> pool = ExprPool()
///     >>> x = pool.symbol("x")
///     >>> px = puiseux_series(sqrt(sin(x)), x, pool.integer(0), 5)
///     >>> px.ramification
///     2
///     >>> [(str(e), str(c)) for e, c in px.terms]
///     [('1/2', '1'), ('5/2', '-1/12'), ('9/2', '1/1440')]
///     >>> str(px.expr)   # doctest: +SKIP
///     '((1 * x^(1/2)) + O(x^5) + (-1/12 * x^(5/2)) + (1/1440 * x^(9/2)))'
///
/// .. note::
///
///    ``x ** Fraction(1, 3)`` is the cube root. ``Expr.__pow__`` used to coerce
///    its exponent through ``f64``, so it arrived as the binary rational
///    ``6004799503160661/18014398509481984`` and this function refused it
///    (``E-SERIES-005``, ramification past the verifiable range) rather than
///    rounding it to the fraction you probably meant. Exact exponents now reach
///    the pool exactly — a ``Fraction``, a ``decimal.Decimal`` and a Python int
///    of any width all do — so ``puiseux_series(sin(x) ** Fraction(1, 3), ...)``
///    expands with ramification 3. A Python ``float`` exponent is still a float
///    node, because that is what it is::
///
///        px = puiseux_series(sin(x) ** Fraction(1, 3), x, pool.integer(0), 5)
///        # px.ramification == 3, terms at 1/3, 7/3, 13/3
#[pyfunction]
#[pyo3(name = "puiseux_series")]
fn py_puiseux_series(
    py: Python<'_>,
    expr: PyRef<PyExpr>,
    var: PyRef<PyExpr>,
    point: &Bound<'_, PyAny>,
    order: u32,
) -> PyResult<PyPuiseuxExpansion> {
    same_pool!("puiseux_series"; expr, var);
    let pool_py = expr.pool.clone_ref(py);
    let point_id = coerce_substituent(&pool_py, point, py)?;
    let px = {
        let pool_ref = pool_py.borrow(py);
        guard_depth_all(&pool_ref.inner, &[expr.id, var.id, point_id])?;
        checked_order("puiseux order", order as usize)?;
        // GIL released for the core call, like `series`: the expander honours
        // `Budget`, and a `request_cancel()` from another Python thread cannot
        // reach it while this one holds the GIL.
        let (id, var_id, pool) = (expr.id, var.id, &pool_ref.inner);
        py.detach(|| core_puiseux_series(id, var_id, point_id, order, pool))
            .map_err(puiseux_error_to_py)?
    };
    let ev = px.evidence();
    Ok(PyPuiseuxExpansion {
        expr_id: px.expr(),
        term_exponents: px.terms().iter().map(|(e, _)| e.clone()).collect(),
        term_coeffs: px.terms().iter().map(|(_, c)| *c).collect(),
        remainder: px.remainder_order().clone(),
        ramification: px.ramification(),
        rungs: ev.rungs,
        conclusive_rungs: ev.conclusive_rungs,
        worst_margin: ev.worst_margin,
        power_check_passed: ev.power_check_passed,
        pool: pool_py,
    })
}

/// `experimental.series_solve(x, p, q, r, x0, order)` — power-series / Frobenius
/// solution of `p·y'' + q·y' + r·y = 0` about `x0`.
///
/// Returns a dict with `kind` (`"ordinary"` / `"regular_singular"`), `order`
/// (int), `x0` (`Expr`), and `solutions`: a list of dicts each with `exponent`
/// (Fraction/int), `coeffs` (list of Fraction/int), `log_coeff`
/// (Fraction/int or `None`), and `expr` (the truncated symbolic `Expr`).
#[pyfunction]
#[pyo3(name = "series_solve")]
fn py_series_solve(
    py: Python<'_>,
    x: PyRef<PyExpr>,
    p: PyRef<PyExpr>,
    q: PyRef<PyExpr>,
    r: PyRef<PyExpr>,
    x0: PyRef<PyExpr>,
    order: usize,
) -> PyResult<Py<PyAny>> {
    same_pool!("series_solve"; x, p, q, r, x0);
    let pool_py = x.pool.clone_ref(py);
    let pool = pool_py.borrow(py);
    guard_depth_all(&pool.inner, &[x.id, p.id, q.id, r.id, x0.id])?;
    let ode = CoreSeriesOde::new(x.id, p.id, q.id, r.id);
    let result =
        core_series_solve(&ode, x0.id, order, &pool.inner).map_err(series_solve_error_to_py)?;
    let d = PyDict::new(py);
    d.set_item(
        "kind",
        match result.kind {
            CorePointKind::Ordinary => "ordinary",
            CorePointKind::RegularSingular => "regular_singular",
        },
    )?;
    d.set_item("order", result.order)?;
    d.set_item(
        "x0",
        PyExpr {
            id: result.x0,
            pool: pool_py.clone_ref(py),
        }
        .into_py_any(py)?,
    )?;
    let sols = PyList::empty(py);
    for s in &result.solutions {
        let sd = PyDict::new(py);
        sd.set_item("exponent", rational_to_py(py, &s.exponent)?)?;
        let coeffs = PyList::empty(py);
        for c in &s.coeffs {
            coeffs.append(rational_to_py(py, c)?)?;
        }
        sd.set_item("coeffs", coeffs)?;
        match &s.log_coeff {
            Some(c) => sd.set_item("log_coeff", rational_to_py(py, c)?)?,
            None => sd.set_item("log_coeff", py.None())?,
        }
        let expr_id = s.to_expr(x.id, x0.id, order, &pool.inner);
        sd.set_item(
            "expr",
            PyExpr {
                id: expr_id,
                pool: pool_py.clone_ref(py),
            }
            .into_py_any(py)?,
        )?;
        sols.append(sd)?;
    }
    d.set_item("solutions", sols)?;
    d.into_py_any(py)
}

#[pyfunction]
#[pyo3(name = "sum_indefinite")]
fn py_sum_indefinite(
    py: Python<'_>,
    expr: PyRef<PyExpr>,
    k: PyRef<PyExpr>,
) -> PyResult<PyDerivedResult> {
    same_pool!("sum_indefinite"; expr, k);
    let derived = {
        let pool = expr.pool.borrow(py);
        guard_depth(&pool.inner, expr.id)?;
        // GIL released for the core call; see `py_integrate`.
        let (id, k_id, pool) = (expr.id, k.id, &pool.inner);
        py.detach(|| core_sum_indefinite(id, k_id, pool))
            .map_err(sum_error_to_py)?
    };
    let mut result = make_derived_result(py, derived, expr.pool.clone_ref(py), None);
    result.gosper_input = Some((expr.id, k.id, None));
    Ok(result)
}

#[pyfunction]
#[pyo3(name = "sum_definite")]
fn py_sum_definite(
    py: Python<'_>,
    expr: PyRef<PyExpr>,
    k: PyRef<PyExpr>,
    lo: PyRef<PyExpr>,
    hi: PyRef<PyExpr>,
) -> PyResult<PyDerivedResult> {
    same_pool!("sum_definite"; expr, k, lo, hi);
    let derived = {
        let pool = expr.pool.borrow(py);
        guard_depth_all(&pool.inner, &[expr.id, k.id, lo.id, hi.id])?;
        let (id, k_id, lo_id, hi_id, pool) = (expr.id, k.id, lo.id, hi.id, &pool.inner);
        py.detach(|| core_sum_definite(id, k_id, lo_id, hi_id, pool))
            .map_err(sum_error_to_py)?
    };
    let mut result = make_derived_result(py, derived, expr.pool.clone_ref(py), None);
    // Infinite bounds are Basel-family table lookups, not Gosper telescopes.
    let hi_infinite = {
        let pool = expr.pool.borrow(py);
        hi.id == pool.inner.pos_infinity()
    };
    if !hi_infinite {
        result.gosper_input = Some((expr.id, k.id, Some((lo.id, hi.id))));
    }
    Ok(result)
}

#[pyfunction]
#[pyo3(name = "product_indefinite")]
fn py_product_indefinite(
    py: Python<'_>,
    expr: PyRef<PyExpr>,
    k: PyRef<PyExpr>,
) -> PyResult<PyDerivedResult> {
    same_pool!("product_indefinite"; expr, k);
    let derived = {
        let pool = expr.pool.borrow(py);
        guard_depth(&pool.inner, expr.id)?;
        let (id, k_id, pool) = (expr.id, k.id, &pool.inner);
        py.detach(|| core_product_indefinite(id, k_id, pool))
            .map_err(product_error_to_py)?
    };
    Ok(make_derived_result(
        py,
        derived,
        expr.pool.clone_ref(py),
        None,
    ))
}

#[pyfunction]
#[pyo3(name = "product_definite")]
fn py_product_definite(
    py: Python<'_>,
    expr: PyRef<PyExpr>,
    k: PyRef<PyExpr>,
    lo: PyRef<PyExpr>,
    hi: PyRef<PyExpr>,
) -> PyResult<PyDerivedResult> {
    same_pool!("product_definite"; expr, k, lo, hi);
    let derived = {
        let pool = expr.pool.borrow(py);
        guard_depth(&pool.inner, expr.id)?;
        let (id, k_id, lo_id, hi_id, pool) = (expr.id, k.id, lo.id, hi.id, &pool.inner);
        py.detach(|| core_product_definite(id, k_id, lo_id, hi_id, pool))
            .map_err(product_error_to_py)?
    };
    let mut result = make_derived_result(py, derived, expr.pool.clone_ref(py), None);
    result.product_input = Some((expr.id, k.id, lo.id, hi.id));
    Ok(result)
}

#[pyfunction]
#[pyo3(name = "solve_linear_recurrence_homogeneous")]
fn py_solve_linear_recurrence_homogeneous(
    py: Python<'_>,
    n: PyRef<PyExpr>,
    coeffs: Vec<(i64, i64)>,
    initials: Vec<PyRef<PyExpr>>,
) -> PyResult<PyExpr> {
    same_pool!("solve_linear_recurrence_homogeneous"; n, initials);
    let rat_coeffs: Vec<Rational> = coeffs
        .into_iter()
        .map(|(a, b)| Rational::from((Integer::from(a), Integer::from(b))))
        .collect();
    let init_ids: Vec<ExprId> = initials.iter().map(|e| e.id).collect();
    let pool_py = n.pool.clone_ref(py);
    let closed = {
        let pool = pool_py.borrow(py);
        core_solve_linear_recurrence_homogeneous(&pool.inner, n.id, &rat_coeffs, &init_ids)
            .map_err(linear_recurrence_error_to_py)?
            .closed_form
    };
    Ok(PyExpr {
        id: closed,
        pool: pool_py,
    })
}

#[pyfunction]
#[pyo3(name = "rsolve", signature = (equation, n, seq_name, initials=None))]
fn py_rsolve(
    py: Python<'_>,
    equation: PyRef<PyExpr>,
    n: PyRef<PyExpr>,
    seq_name: &str,
    initials: Option<Py<PyAny>>,
) -> PyResult<PyExpr> {
    same_pool!("rsolve"; equation, n);
    let init_storage: Option<BTreeMap<i64, ExprId>> = match initials {
        None => None,
        Some(obj) => {
            let b = obj.bind(py);
            if b.is_none() {
                None
            } else {
                let d = b.cast::<PyDict>().map_err(|_| {
                    PyTypeError::new_err("initials must be dict[int, Expr] or None")
                })?;
                let mut m = BTreeMap::new();
                for (k, v) in d.iter() {
                    let ki: i64 = k.extract()?;
                    let ve = extract_expr_in(&v, &equation.pool, "rsolve", "an initial value")?;
                    m.insert(ki, ve.id);
                }
                Some(m)
            }
        }
    };
    let pool_py = equation.pool.clone_ref(py);
    let id = {
        let pool = pool_py.borrow(py);
        // GIL released for the core calls; see `py_integrate`.
        let (eq_id, n_id, pool, inits) = (equation.id, n.id, &pool.inner, init_storage.as_ref());
        py.detach(|| {
            core_rsolve(pool, eq_id, n_id, seq_name, inits)
                .map(|raw| core_simplify(raw, pool).value)
        })
        .map_err(rsolve_error_to_py)?
    };
    Ok(PyExpr { id, pool: pool_py })
}

/// Check the WZ identity ``F(n+1,k) - F(n,k) = G(n,k+1) - G(n,k)``.
///
/// Returns ``True`` only when the identity is *proved* and ``False`` only when
/// it is *refuted*.  The test is exact: both sides are normalised in
/// ``Q(n)(k)`` (for proper hypergeometric ``F``, ``G`` -- gamma, factorial,
/// binomial, pochhammer -- the identity is divided by ``F`` and the ratios of
/// factorials reduced to rational functions), and a counterexample search at
/// small integers can also refute.
///
/// Raises ``SumError`` (``E-SUM-001``) when neither a proof nor a refutation
/// is available, instead of answering ``False``.
#[pyfunction]
#[pyo3(name = "verify_wz_pair")]
fn py_verify_wz_pair(
    py: Python<'_>,
    f: PyRef<PyExpr>,
    g: PyRef<PyExpr>,
    n: PyRef<PyExpr>,
    k: PyRef<PyExpr>,
) -> PyResult<bool> {
    same_pool!("verify_wz_pair"; f, g, n, k);
    let pool = f.pool.borrow(py);
    guard_depth_all(&pool.inner, &[f.id, g.id, n.id, k.id])?;
    let pair = WzPair { f: f.id, g: g.id };
    match core_verify_wz_pair_verdict(&pair, n.id, k.id, &pool.inner) {
        WzVerdict::Proved => Ok(true),
        WzVerdict::Refuted => Ok(false),
        WzVerdict::Undecided => Err(sum_error_to_py(SumError::NotHypergeometric(
            "verify_wz_pair: undecided; the pair is neither proved nor refuted \
             (F and G are not proper hypergeometric terms with a rational quotient)"
                .into(),
        ))),
    }
}

// ---------------------------------------------------------------------------
// P1 item 7 — creative telescoping / holonomic (D-finite) machinery
// ---------------------------------------------------------------------------

fn holonomic_error_to_py(e: CoreHolonomicError, mut side: SideChannel) -> PyErr {
    Python::attach(|py| {
        if let Some(err) = side.budget_err(py) {
            return err;
        }
        let exc_type = py.get_type::<PyHolonomicError>();
        make_structured_err(py, &exc_type, &e)
    })
}

/// `BudgetExceededError` for a call that an `alkahest_core::budget`
/// checkpoint stopped, or `None` if no trip was recorded on this thread.
///
/// Engines whose error enums are public and exhaustive (`HolonomicError`,
/// `Telescoping2dError`, `SosError`, …) cannot grow a `Budget` variant without
/// a major semver break, so they return their own "gave up" variant and leave
/// the real cause in `budget::take_trip()`. Recovering it here is what keeps a
/// resource stop **distinguishable** from a search that genuinely covered its
/// grid: a loop that read `E-HOLO-041` or `E-SOS-002` as "no certificate
/// exists" would record a false negative.
fn budget_trip_into_py(trip: alkahest_core::budget::BudgetTrip) -> PyErr {
    Python::attach(|py| {
        let exc_type = py.get_type::<PyBudgetExceededError>();
        make_structured_err(py, &exc_type, &trip)
    })
}

fn budget_trip_to_py(py: Python<'_>) -> Option<PyErr> {
    let trip = alkahest_core::budget::take_trip()?;
    let exc_type = py.get_type::<PyBudgetExceededError>();
    Some(make_structured_err(py, &exc_type, &trip))
}

/// Modular-evaluation errors, raised as the *same* Python `HolonomicError`.
///
/// `ModularError` is a separate Rust enum only because `HolonomicError` is
/// public and exhaustive, so adding variants to it is a major-version break.
/// The Python surface deliberately does not reflect that split: the codes
/// (`E-HOLO-006`/`007`/`008`) and the exception class are what a caller
/// catches, and both are unchanged.
fn holonomic_modular_error_to_py(e: CoreHolonomicModularError) -> PyErr {
    Python::attach(|py| {
        let exc_type = py.get_type::<PyHolonomicError>();
        make_structured_err(py, &exc_type, &e)
    })
}

/// A **verified** Zeilberger certificate, returned by :func:`alkahest.zeilberger`.
///
/// Carries the recurrence coefficients ``a_0(n), …, a_J(n)`` and the rational
/// certificate ``R(n, k)`` satisfying, as an exact identity in ``Q(n)(k)``,
///
/// ``Σ_i a_i(n)·F(n+i, k) = G(n, k+1) − G(n, k)``  with  ``G = R·F``.
///
/// That identity is re-checked exactly before this object is constructed — a
/// returned certificate is a proof, not a numerical match.
///
/// **It is an identity in ``k``, and only that.**  A recurrence for the *sum*
/// ``S(n) = Σ_{k=k_lo}^{k_hi} F(n,k)`` is a second statement, and it is decided
/// separately over the range in :attr:`limits` — see :attr:`boundary`, which is
/// ``"vanishes"``, ``"nonzero"`` or ``"unknown"``:
///
/// * ``"vanishes"`` — proved; ``Σ_i a_i(n)·S(n+i) = 0`` holds for the sum.
/// * ``"nonzero"`` — proved; the recurrence is the **inhomogeneous**
///   ``Σ_i a_i(n)·S(n+i) = b(n)`` with ``b(n)`` returned as
///   :attr:`boundary_rhs`.  Still a theorem, just not the homogeneous one.
/// * ``"unknown"`` — neither was established.  **Nothing** follows about the
///   sum; :attr:`boundary_reason` says what stopped the proof.
///
/// The distinction is not cosmetic.  For ``Σ_{k=0}^{n} C(n,k)/(k+1)`` the
/// certificate is perfectly valid and the homogeneous recurrence is *false* —
/// the true relation is ``(n+2)·S(n+1) − (2n+2)·S(n) = 1``.  Reading a
/// recurrence off a certificate without this verdict is how a valid certificate
/// becomes a false theorem.
///
/// A verdict is also not a statement about every ``n``.  The range in
/// :attr:`limits` need not *be* a range at every ``n`` — ``k = 3..n−3`` runs
/// backwards at ``n = 3, 4`` — and the telescoping needs ``G = R·F`` to be
/// finite at every integer ``k`` in it.  :attr:`boundary_valid_from` and
/// :attr:`certificate_poles` carry those two bounds, rather than leaving a bare
/// ``b(n)`` with an implied "for every ``n``" attached to it.
#[pyclass(name = "ZeilbergerCertificate")]
struct PyZeilbergerCertificate {
    order: usize,
    order_is_minimal: bool,
    coeff_ids: Vec<ExprId>,
    certificate_id: ExprId,
    boundary_id: ExprId,
    pool: Py<PyExprPool>,
    derivation: String,
    /// Kept so that :meth:`boundary_at` can re-decide the hypothesis over a
    /// different range without re-running the search.
    result: CoreZeilbergerResult,
    term_id: ExprId,
    n_id: ExprId,
    k_id: ExprId,
    limits: (ExprId, ExprId),
    verdict: CoreBoundaryVerdict,
}

#[pymethods]
impl PyZeilbergerCertificate {
    /// Recurrence order ``J``; ``len(coeffs) == order + 1``.
    ///
    /// Minimal only when :attr:`order_is_minimal` says so — the default search
    /// does not establish it.
    #[getter]
    fn order(&self) -> usize {
        self.order
    }

    /// Whether the search **established** that no lower-order relation exists
    /// *at certificate degree* ``<= max_degree``.
    ///
    /// ``True`` means every order below :attr:`order` was refused at every
    /// certificate degree up to ``max_degree``.  ``False`` means *not
    /// established* — never "a lower order exists", since a lower-order
    /// relation that had been found would have been returned instead.
    ///
    /// The degree bound is part of the claim and not a detail: a lower-order
    /// relation whose certificate needs a degree above ``max_degree`` was
    /// never probed, so ``True`` is minimality within the grid that was swept
    /// rather than minimality for the summand.  Order–degree trade-offs are a
    /// real phenomenon here, so state the bound alongside the flag.
    ///
    /// The default search visits the ``(order, degree)`` grid cheapest-first,
    /// so it can reach a cheap order-2 probe before an expensive order-1 one;
    /// an order-2 result therefore does not rule out order 1 and this flag is
    /// ``False``.  It is ``True`` for order 1 (nothing is lower) and whenever
    /// the cost-ordered plan happened to exhaust every lower order first.  Pass
    /// ``minimal=True`` to :func:`alkahest.zeilberger` to search
    /// order-ascending and get the claim, at the cost of the low-order sweep.
    #[getter]
    fn order_is_minimal(&self) -> bool {
        self.order_is_minimal
    }

    /// ``[a_0(n), …, a_J(n)]`` — polynomial coefficients of the recurrence.
    #[getter]
    fn coeffs(&self, py: Python<'_>) -> Vec<PyExpr> {
        self.coeff_ids
            .iter()
            .map(|&id| PyExpr {
                id,
                pool: self.pool.clone_ref(py),
            })
            .collect()
    }

    /// The index symbol ``n`` the coefficient polynomials are written in.
    ///
    /// The symbol *this* certificate was built with, out of *this*
    /// certificate's :class:`ExprPool` — the only ``n`` that can be combined
    /// with :attr:`coeffs`, since expressions from two pools cannot meet.
    /// Anything downstream that needs the index variable should take it from
    /// here rather than make one of its own; that is why ``n`` is optional on
    /// :func:`alkahest.experimental.asymptotics_from_recurrence`.
    #[getter]
    fn n(&self, py: Python<'_>) -> PyExpr {
        PyExpr {
            id: self.n_id,
            pool: self.pool.clone_ref(py),
        }
    }

    /// ``R(n, k)`` — the rational certificate, with ``G(n,k) = R(n,k)·F(n,k)``.
    #[getter]
    fn certificate(&self, py: Python<'_>) -> PyExpr {
        let _ = py;
        PyExpr {
            id: self.certificate_id,
            pool: self.pool.clone_ref(py),
        }
    }

    /// ``G(n, k) = R(n, k)·F(n, k)`` — the telescoped quantity.
    ///
    /// The recurrence for a *sum* over ``k = k_lo .. k_hi`` is
    /// ``Σ_i a_i(n)·S(n+i) = G(n, k_hi+1) − G(n, k_lo)``; substitute the two
    /// endpoints here to find out whether that difference vanishes, which is the
    /// hypothesis listed in :attr:`side_conditions`.
    #[getter]
    fn boundary_term(&self, py: Python<'_>) -> PyExpr {
        let _ = py;
        PyExpr {
            id: self.boundary_id,
            pool: self.pool.clone_ref(py),
        }
    }

    /// The summation range the boundary verdict is about, as
    /// ``(k_lo, k_hi)``.
    ///
    /// It defaults to ``(0, n)`` — the ``Σ_{k=0}^{n}`` convention the classical
    /// identities and the OEIS formula field use — and is echoed here so the
    /// assumption is on the record rather than silent.  A caller summing over
    /// anything else passes ``limits=`` and gets a verdict about *that* range.
    #[getter]
    fn limits(&self, py: Python<'_>) -> (PyExpr, PyExpr) {
        (
            PyExpr {
                id: self.limits.0,
                pool: self.pool.clone_ref(py),
            },
            PyExpr {
                id: self.limits.1,
                pool: self.pool.clone_ref(py),
            },
        )
    }

    /// ``"vanishes"``, ``"nonzero"`` or ``"unknown"`` — whether a recurrence for
    /// the *sum* over :attr:`limits` follows from this certificate, and which.
    ///
    /// See the class documentation for what each verdict licenses.  Only
    /// ``"unknown"`` means *no* statement about the sum may be made.
    #[getter]
    fn boundary(&self) -> &'static str {
        self.verdict.tag()
    }

    /// The smallest ``n`` this verdict is claimed for, or ``None``.
    ///
    /// A verdict is a statement about ``S(n)``, and the range in :attr:`limits`
    /// is not a range at every ``n``: ``k = 3..n−3`` runs *backwards* at
    /// ``n = 3`` and ``n = 4``, where a sum over it is ``0`` under one reading
    /// and a signed sum under the other.  The relation is false there, so those
    /// ``n`` are excluded instead of being claimed — this attribute is where the
    /// exclusion is recorded, and ``None`` means none was needed.
    ///
    /// It is a bound on ``n``, not a promise about it: the standing conditions
    /// in :attr:`side_conditions` still apply above it, and it only says
    /// anything next to a verdict — when :attr:`boundary` is ``"unknown"``
    /// nothing is claimed at any ``n`` regardless of what this holds.
    #[getter]
    fn boundary_valid_from(&self) -> Option<i64> {
        self.verdict.valid_from
    }

    /// Integer points ``k`` inside :attr:`limits` where the telescoping breaks,
    /// as expressions in ``n``.
    ///
    /// ``G(n,k) = R(n,k)·F(n,k)`` has to be finite at every integer ``k`` in the
    /// range for ``Σ_k (G(n,k+1) − G(n,k))`` to collapse to the two endpoints.
    /// A pole of the certificate at an interior point — ``k = (n+3)/2`` for
    /// ``C(n,k)/(n−2k+1)`` over ``k = 0..n``, an integer for every odd ``n`` —
    /// breaks it in the *middle* of the sum, where no boundary value can see it.
    /// Poles of the summand itself, which leave ``S(n)`` undefined, are listed
    /// here too.
    ///
    /// Non-empty implies :attr:`boundary` is ``"unknown"``.  Empty is not a
    /// proof that there are none: locations with a denominator past ``4``, or
    /// that only enter the range for large ``n``, are not searched for.
    #[getter]
    fn certificate_poles(&self, py: Python<'_>) -> Vec<PyExpr> {
        self.verdict
            .certificate_poles
            .iter()
            .map(|&id| PyExpr {
                id,
                pool: self.pool.clone_ref(py),
            })
            .collect()
    }

    /// ``b(n)`` in ``Σ_i a_i(n)·S(n+i) = b(n)``, or ``None``.
    ///
    /// Present exactly when :attr:`boundary` is ``"nonzero"``.  When the verdict
    /// is ``"vanishes"`` the right-hand side is ``0`` and this is ``None``;
    /// when it is ``"unknown"`` there is no recurrence for the sum to write down.
    #[getter]
    fn boundary_rhs(&self, py: Python<'_>) -> Option<PyExpr> {
        match &self.verdict.status {
            CoreBoundaryStatus::Nonzero { rhs, .. } => Some(PyExpr {
                id: *rhs,
                pool: self.pool.clone_ref(py),
            }),
            _ => None,
        }
    }

    /// Why the boundary verdict came out as it did, in one sentence.
    ///
    /// For ``"unknown"`` this is what stopped the proof — "the limits were not
    /// supplied", "the certificate has a pole at the endpoint" — which is what
    /// tells a caller whether to retry with a better range or close the branch.
    #[getter]
    fn boundary_reason(&self) -> String {
        match &self.verdict.status {
            CoreBoundaryStatus::Vanishes => {
                "the boundary difference was proved to vanish in exact arithmetic".to_string()
            }
            CoreBoundaryStatus::Nonzero { witness_n, .. } => format!(
                "the boundary difference is not identically zero: b({witness_n}) != 0 in exact \
                 arithmetic"
            ),
            CoreBoundaryStatus::Unknown { reason } => reason.clone(),
        }
    }

    /// Whether a recurrence for the sum may be read off at all.
    ///
    /// ``True`` for ``"vanishes"`` (homogeneous) and ``"nonzero"``
    /// (inhomogeneous, with :attr:`boundary_rhs`), ``False`` for ``"unknown"``.
    #[getter]
    fn implies_sum_recurrence(&self) -> bool {
        self.verdict.implies_sum_recurrence()
    }

    /// Re-decide the boundary hypothesis over a different summation range.
    ///
    /// Returns a ``dict`` with the same keys as the attributes above —
    /// ``boundary``, ``rhs``, ``reason``, ``valid_from``, ``certificate_poles``,
    /// ``side_conditions`` — without re-running the search, which is the
    /// expensive half.  Use it to ask what the *same* certificate says about
    /// ``k = 0..n-1`` as well as ``k = 0..n``.
    #[pyo3(signature = (k_lo, k_hi))]
    fn boundary_at(
        &self,
        py: Python<'_>,
        k_lo: &Bound<'_, PyAny>,
        k_hi: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyDict>> {
        let lo = coerce_limit(py, &self.pool, k_lo, "k_lo")?;
        let hi = coerce_limit(py, &self.pool, k_hi, "k_hi")?;
        let (verdict, conditions) = {
            let pool = self.pool.borrow(py);
            let verdict = core_boundary_verdict(
                &self.result,
                self.term_id,
                self.n_id,
                self.k_id,
                Some((lo, hi)),
                &pool.inner,
            );
            let range = format_range(&pool.inner, lo, hi);
            let conditions = verdict.side_conditions(&range, &pool.inner);
            (verdict, conditions)
        };
        let out = PyDict::new(py);
        out.set_item("boundary", verdict.tag())?;
        let rhs = match &verdict.status {
            CoreBoundaryStatus::Nonzero { rhs, .. } => Some(Py::new(
                py,
                PyExpr {
                    id: *rhs,
                    pool: self.pool.clone_ref(py),
                },
            )?),
            _ => None,
        };
        out.set_item("rhs", rhs)?;
        out.set_item(
            "reason",
            match &verdict.status {
                CoreBoundaryStatus::Vanishes => {
                    "the boundary difference was proved to vanish in exact arithmetic".to_string()
                }
                CoreBoundaryStatus::Nonzero { witness_n, .. } => {
                    format!("the boundary difference is not identically zero: b({witness_n}) != 0")
                }
                CoreBoundaryStatus::Unknown { reason } => reason.clone(),
            },
        )?;
        out.set_item("valid_from", verdict.valid_from)?;
        let poles: Vec<Py<PyExpr>> = verdict
            .certificate_poles
            .iter()
            .map(|&id| {
                Py::new(
                    py,
                    PyExpr {
                        id,
                        pool: self.pool.clone_ref(py),
                    },
                )
            })
            .collect::<PyResult<_>>()?;
        out.set_item("certificate_poles", poles)?;
        out.set_item("side_conditions", conditions)?;
        Ok(out.unbind())
    }

    /// Hypotheses the certificate does **not** establish, as plain strings.
    ///
    /// Mirrors ``DerivedResult.verification["side_conditions"]``.  This tracks
    /// :attr:`boundary`: a discharged hypothesis, a refuted one and an open one
    /// read differently, so a loop that only looks at this list still cannot
    /// mistake the three.  It is never empty — even a proved boundary is a
    /// statement about the ``n`` at which everything involved is defined, and a
    /// permanent record of which range was assumed.
    #[getter]
    fn side_conditions(&self, py: Python<'_>) -> Vec<String> {
        let pool = self.pool.borrow(py);
        let range = format_range(&pool.inner, self.limits.0, self.limits.1);
        self.verdict.side_conditions(&range, &pool.inner)
    }

    /// Human-readable derivation log for the search that produced this.
    #[getter]
    fn derivation(&self) -> String {
        self.derivation.clone()
    }

    /// Lean 4 certificate for the telescoping identity, or ``None``.
    ///
    /// The emitted ``example`` binds ``F : ℝ → ℝ → ℝ`` and reals ``n k``,
    /// assumes ``F``'s hypergeometric shift relations with denominators
    /// cleared (``D(n,k)·F(n+1,k) = N(n,k)·F(n,k)``, one per shift in ``n``
    /// and one in ``k`` — they hold for the summand wherever it is defined)
    /// and that every denominator it divides by is nonzero, and proves
    ///
    /// ``Σ_j a_j(n)·F(n+j,k) = R(n,k+1)·F(n,k+1) − R(n,k)·F(n,k)``
    ///
    /// with ``field_simp; ring``. A WZ pair is the order-1 case. The
    /// recurrence for the *sum* is not part of the statement (see
    /// :attr:`boundary`).
    ///
    /// Returns ``None`` when no sound statement can be printed (order above 6,
    /// a polynomial of total degree above 24, a variable name that is not a
    /// Lean identifier); :func:`alkahest.to_lean` turns that into
    /// ``CertificateUnavailableError`` (``E-CERT-001``).
    ///
    /// Example::
    ///
    ///     z = alkahest.zeilberger(binomial(n, k)**2, n, k)
    ///     print(alkahest.to_lean(z))   # same as z.to_lean()
    fn to_lean(&self, py: Python<'_>) -> Option<String> {
        let pool = self.pool.borrow(py);
        let (term, n, k, pool) = (self.term_id, self.n_id, self.k_id, &pool.inner);
        let result = &self.result;
        let src = py.detach(|| alkahest_core::lean::emit_zeilberger_cert(term, n, k, result, pool));
        (!src.is_empty()).then_some(src)
    }

    fn __repr__(&self, py: Python<'_>) -> String {
        let pool = self.pool.borrow(py);
        let coeffs: Vec<String> = self
            .coeff_ids
            .iter()
            .map(|&id| pool.inner.display(id).to_string())
            .collect();
        format!(
            "ZeilbergerCertificate(order={}{}, boundary={}, coeffs=[{}], certificate={})",
            self.order,
            if self.order_is_minimal {
                " [minimal]"
            } else {
                ""
            },
            self.verdict.tag(),
            coeffs.join(", "),
            pool.inner.display(self.certificate_id)
        )
    }
}

/// A summation limit written as an `Expr` or as a plain Python `int`.
fn coerce_limit(
    py: Python<'_>,
    pool_py: &Py<PyExprPool>,
    v: &Bound<'_, PyAny>,
    which: &str,
) -> PyResult<ExprId> {
    if let Ok(e) = v.extract::<PyRef<PyExpr>>() {
        if !e.pool.is(pool_py) {
            return Err(cross_pool_err(format!(
                "[E-POOL-001] {which} belongs to a different ExprPool than the term"
            )));
        }
        return Ok(e.id);
    }
    if let Ok(i) = v.extract::<i64>() {
        let pool = pool_py.borrow(py);
        return Ok(pool.inner.integer(i));
    }
    Err(PyTypeError::new_err(format!(
        "{which} must be an alkahest Expr or an int, got {}",
        v.get_type()
    )))
}

fn format_range(pool: &ExprPool, lo: ExprId, hi: ExprId) -> String {
    format!("k = {}..{}", pool.display(lo), pool.display(hi))
}

/// `alkahest.zeilberger(term, n, k, *, limits=None, max_order=4, max_degree=16, minimal=False) -> ZeilbergerCertificate`
///
/// Zeilberger's algorithm (creative telescoping) for a proper hypergeometric
/// term ``F(n, k)``.  Returns a **verified** certificate: the recurrence
/// ``Σ_i a_i(n)·F(n+i,k) = ΔG`` with ``G = R·F`` is re-checked as an exact
/// identity in ``Q(n)(k)`` before it is returned.
///
/// The verified statement is that identity in ``k``.  A recurrence for the
/// **sum** ``S(n) = Σ_{k=k_lo}^{k_hi} F(n,k)`` is a separate claim, and it is
/// decided here rather than left to the caller:
/// :attr:`~alkahest.ZeilbergerCertificate.boundary` is ``"vanishes"`` (the
/// homogeneous recurrence holds), ``"nonzero"`` (the inhomogeneous one does,
/// with ``b(n)`` in
/// :attr:`~alkahest.ZeilbergerCertificate.boundary_rhs`) or ``"unknown"``
/// (nothing follows about the sum).
///
/// ``limits`` is the summation range as ``(k_lo, k_hi)``, each an ``Expr`` or an
/// ``int``.  It **defaults to** ``(0, n)`` — ``Σ_{k=0}^{n}``, the convention the
/// classical identities and the OEIS formula field use — and the range actually
/// used is echoed back on
/// :attr:`~alkahest.ZeilbergerCertificate.limits`, so the assumption is on the
/// record rather than silent.  The verdict is about *that* range and changes
/// with it: truncating ``Σ_{k=0}^{n}`` to ``Σ_{k=0}^{n-1}`` generally turns
/// ``"vanishes"`` into ``"nonzero"``.  A range this analysis cannot place —
/// endpoints that are not integer-affine in ``n`` — is ``"unknown"``, never
/// ``"vanishes"``.
///
/// ``max_order`` and ``max_degree`` are upper **bounds**, not starting points.
/// The search visits the ``(order, degree)`` grid by iterative deepening,
/// cheapest candidate first, and returns the first relation that passes exact
/// verification — so raising either bound widens what can be found without
/// slowing down an input that was already decided at a low order and degree.
///
/// **The order it returns is not claimed to be minimal.**  Cheapest-first means
/// a cheap order-2 probe can be reached before an expensive order-1 one, so an
/// order-2 result does not rule out an order-1 relation;
/// :attr:`~alkahest.ZeilbergerCertificate.order_is_minimal` is ``False`` to say
/// so rather than leaving it to be assumed.  Pass ``minimal=True`` to search
/// **order-ascending** instead — every degree ``0..=max_degree`` at order ``J``
/// is refused before order ``J+1`` is tried — and the flag is set.
///
/// What that establishes is **minimality at certificate degree
/// ``<= max_degree``**, not minimality outright: a lower-order relation whose
/// certificate needs a higher degree than the bound is never probed, and
/// order–degree trade-offs are real in creative telescoping.  So
/// ``order_is_minimal`` is a statement about the grid that was swept, and
/// ``max_degree`` is part of it — raise the bound if the minimality is what
/// the caller is after.  Order-ascending is the hopeless low-order sweep the
/// default plan exists to avoid, and it costs accordingly; ask for it when
/// minimality is the result, not as a habit.
///
/// Raises :exc:`alkahest.HolonomicError` rather than guessing when ``term`` is
/// outside the proper hypergeometric class (``E-HOLO-001``) or when the bounded
/// search is exhausted (``E-HOLO-002``).
// Eight parameters, of which five are keyword-only with defaults on the Python
// side. `clippy::too_many_arguments` is about call sites that have to remember
// an order; this signature has none, so collapsing it into an options struct
// would only put a Rust shape between the caller and the keywords they type.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(
    name = "zeilberger",
    signature = (term, n, k, *, limits = None, max_order = 4, max_degree = 16, minimal = false)
)]
fn py_zeilberger(
    py: Python<'_>,
    term: PyRef<PyExpr>,
    n: PyRef<PyExpr>,
    k: PyRef<PyExpr>,
    limits: Option<(Bound<'_, PyAny>, Bound<'_, PyAny>)>,
    max_order: usize,
    max_degree: usize,
    minimal: bool,
) -> PyResult<PyZeilbergerCertificate> {
    same_pool!("zeilberger"; term, n, k);
    let pool_py = term.pool.clone_ref(py);
    let opts = CoreZeilbergerOpts {
        max_order,
        max_degree,
    };
    let search = if minimal {
        CoreOrderSearch::MinimalOrder
    } else {
        CoreOrderSearch::CostOrdered
    };
    // The default is stated, not inferred: `Σ_{k=0}^{n}`, echoed back on the
    // result so a caller summing over something else sees the mismatch.
    let limits = match limits {
        Some((lo, hi)) => (
            coerce_limit(py, &pool_py, &lo, "limits[0]")?,
            coerce_limit(py, &pool_py, &hi, "limits[1]")?,
        ),
        None => {
            let pool = pool_py.borrow(py);
            core_natural_limits(n.id, &pool.inner)
        }
    };
    guard_depth_all(
        &pool_py.borrow(py).inner,
        &[term.id, n.id, k.id, limits.0, limits.1],
    )?;
    let (
        order,
        order_is_minimal,
        coeff_ids,
        certificate_id,
        boundary_id,
        derivation,
        result,
        status,
    ) = {
        let pool = pool_py.borrow(py);
        let (derived, side) =
            core_call(|| core_zeilberger_search(term.id, n.id, k.id, &pool.inner, &opts, search));
        let derived = derived.map_err(|e| holonomic_error_to_py(e, side))?;
        let derivation = derived.log.display_with(&pool.inner).to_string();
        let report = derived.value;
        let boundary = core_boundary_term(&report.result, term.id, &pool.inner);
        let status = core_boundary_verdict(
            &report.result,
            term.id,
            n.id,
            k.id,
            Some(limits),
            &pool.inner,
        );
        (
            report.result.order,
            report.order_is_minimal,
            report.result.coeffs.clone(),
            report.result.certificate,
            boundary,
            derivation,
            report.result,
            status,
        )
    };
    Ok(PyZeilbergerCertificate {
        order,
        order_is_minimal,
        coeff_ids,
        certificate_id,
        boundary_id,
        pool: pool_py,
        derivation,
        result,
        term_id: term.id,
        n_id: n.id,
        k_id: k.id,
        limits,
        verdict: status,
    })
}

// ---------------------------------------------------------------------------
// M4(b) — q-analogue creative telescoping (q-Zeilberger)
// ---------------------------------------------------------------------------

/// A **verified** ``q``-Zeilberger certificate, from
/// :func:`alkahest.experimental.q_zeilberger`.
///
/// The recurrence ``Σ_i a_i(q**n)·F(n+i,k) = G(n,k+1) − G(n,k)`` with
/// ``G = R·F`` is re-checked as an exact identity in ``Q(q)(q**n)(q**k)``
/// before this object is constructed, exactly as the classical
/// :class:`~alkahest.ZeilbergerCertificate` is.
///
/// **The verdict on the sum is two-valued here**, not three:
/// :attr:`boundary` is ``"vanishes"`` (proved: ``Σ_i a_i(q**n)·S(n+i) = 0``
/// for ``S(n) = Σ_{k ∈ Z} F(n,k)``, a finite sum over the proved
/// :attr:`support` window) or ``"unknown"`` (nothing may be claimed about the
/// sum). There is no ``"nonzero"`` arm: an inhomogeneity ``b(n)`` for a
/// ``q``-sum needs endpoint values that are not rational in ``q**n``, and an
/// unproved ``b(n)`` would be worse than none.
///
/// ``q`` is treated as **transcendental** throughout. A verdict is an identity
/// in ``Q(q)``; it does not license specialising ``q`` to a root of unity,
/// which is a separate step with its own hypotheses.
#[pyclass(name = "QZeilbergerCertificate")]
struct PyQZeilbergerCertificate {
    order: usize,
    order_is_minimal: bool,
    probes: usize,
    coeff_ids: Vec<ExprId>,
    certificate_id: ExprId,
    pool: Py<PyExprPool>,
    derivation: String,
    q_id: ExprId,
    cert: CoreQCertificate,
    n_min: i64,
}

#[pymethods]
impl PyQZeilbergerCertificate {
    /// Recurrence order ``J``; ``len(coeffs) == order + 1``.
    #[getter]
    fn order(&self) -> usize {
        self.order
    }

    /// Whether the search **established** that no lower-order relation exists.
    ///
    /// ``False`` means *not established*, never "a lower order exists" — the
    /// same convention as the classical certificate's.
    #[getter]
    fn order_is_minimal(&self) -> bool {
        self.order_is_minimal
    }

    /// How many ``(order, degree)`` probes the search made.
    #[getter]
    fn probes(&self) -> usize {
        self.probes
    }

    /// ``[a_0, …, a_J]`` — the recurrence coefficients, as expressions in
    /// ``q`` and ``q**n``.
    #[getter]
    fn coeffs(&self, py: Python<'_>) -> Vec<PyExpr> {
        self.coeff_ids
            .iter()
            .map(|&id| PyExpr {
                id,
                pool: self.pool.clone_ref(py),
            })
            .collect()
    }

    /// ``R`` — the rational certificate, with ``G(n,k) = R·F(n,k)``.
    #[getter]
    fn certificate(&self, py: Python<'_>) -> PyExpr {
        PyExpr {
            id: self.certificate_id,
            pool: self.pool.clone_ref(py),
        }
    }

    /// ``"vanishes"`` or ``"unknown"`` — whether a recurrence for the *sum*
    /// follows from this certificate.
    #[getter]
    fn boundary(&self) -> &'static str {
        self.cert.boundary.tag()
    }

    /// Whether a recurrence for the sum may be read off at all.
    #[getter]
    fn implies_sum_recurrence(&self) -> bool {
        self.cert.boundary.implies_sum_recurrence()
    }

    /// Why the boundary verdict came out as it did, in one sentence.
    #[getter]
    fn boundary_reason(&self) -> String {
        match &self.cert.boundary {
            CoreQBoundaryStatus::Vanishes { n_min, .. } => format!(
                "the summand was proved to have finite support in k and to be finite at every \
                 integer k, so the sum over all integer k obeys the homogeneous recurrence for \
                 every n >= {n_min}"
            ),
            CoreQBoundaryStatus::Unknown { reason } => reason.clone(),
        }
    }

    /// The proved support window ``(lo, hi)`` in ``k`` as strings in ``n``, or
    /// ``None`` when the verdict is ``"unknown"`` or the window is not a single
    /// affine bound on each side.
    ///
    /// ``S(n) = Σ_{k ∈ Z} F(n,k)`` is the sum the verdict is about, and this is
    /// the finite range it equals: the summand was proved to vanish outside it.
    #[getter]
    fn support(&self) -> Option<(String, String)> {
        match &self.cert.boundary {
            CoreQBoundaryStatus::Vanishes { support, .. } => support.clone(),
            CoreQBoundaryStatus::Unknown { .. } => None,
        }
    }

    /// Hypotheses the certificate does **not** establish, as plain strings.
    #[getter]
    fn side_conditions(&self) -> Vec<String> {
        self.cert.boundary.side_conditions()
    }

    /// Human-readable derivation log.
    #[getter]
    fn derivation(&self) -> String {
        self.derivation.clone()
    }

    /// ``S(n0) = Σ_{k ∈ Z} F(n0, k)`` as an exact polynomial in ``q``.
    ///
    /// Computed from the definition of the ``q``-Pochhammer symbol, **not**
    /// through the shift quotients the search used — which is what makes
    /// checking the returned recurrence against these values an independent
    /// check rather than a restatement of the certificate.
    ///
    /// Raises :exc:`alkahest.HolonomicError` when the support window is not
    /// established, since then the sum is not a finite sum to evaluate.
    fn sum_term(&self, py: Python<'_>, n0: i64) -> PyResult<PyExpr> {
        let pool = self.pool.borrow(py);
        let (value, side) = core_call(|| self.cert.term.sum_at(n0, self.n_min));
        let value = value.map_err(|e| q_holonomic_error_to_py(e, side))?;
        let id = alkahest_core::holonomic::hyperterm::rn_to_expr(&pool.inner, self.q_id, &value);
        let id = alkahest_core::simplify::simplify(id, &pool.inner).value;
        Ok(PyExpr {
            id,
            pool: self.pool.clone_ref(py),
        })
    }

    /// ``specialize_at_root_of_unity(d, n) -> QRootOfUnitySpecialization``
    ///
    /// Decide whether the proved ``Q(q)`` recurrence survives ``q = ζ_d``, a
    /// primitive ``d``-th root of unity — the step between what this
    /// certificate proves and the ``q``-supercongruence literature.
    ///
    /// The hypotheses (no pole in any ``a_i(q**n)`` or ``S(n+i)`` at ``ζ_d``)
    /// are decided **exactly**, by polynomial divisibility by ``Φ_d(q)`` over
    /// ``Q``; nothing is evaluated numerically. The result carries a
    /// three-valued verdict — ``"specializes"``, ``"obstructed"``,
    /// ``"unknown"`` — and refuses to offer a specialised value when a
    /// hypothesis fails.
    ///
    /// ``d = 1`` means ``ζ_1 = 1``: the classical ``q → 1`` limit.
    #[pyo3(signature = (d, n))]
    fn specialize_at_root_of_unity(
        &self,
        py: Python<'_>,
        d: u32,
        n: i64,
    ) -> PyResult<PyQRootOfUnitySpecialization> {
        let (spec, side) = core_call(|| core_q_specialize_at_root_of_unity(&self.cert, d, n));
        let spec = spec.map_err(|e| q_holonomic_error_to_py(e, side))?;
        Ok(PyQRootOfUnitySpecialization {
            spec,
            pool: self.pool.clone_ref(py),
            q_id: self.q_id,
        })
    }

    fn __repr__(&self, py: Python<'_>) -> String {
        let pool = self.pool.borrow(py);
        let coeffs: Vec<String> = self
            .coeff_ids
            .iter()
            .map(|&id| pool.inner.display(id).to_string())
            .collect();
        format!(
            "QZeilbergerCertificate(order={}{}, boundary={}, coeffs=[{}])",
            self.order,
            if self.order_is_minimal {
                " [minimal]"
            } else {
                ""
            },
            self.cert.boundary.tag(),
            coeffs.join(", ")
        )
    }
}

/// The verdict on specialising a ``q``-Zeilberger certificate at a primitive
/// ``d``-th root of unity, from
/// :meth:`~alkahest.experimental.QZeilbergerCertificate.specialize_at_root_of_unity`.
///
/// ``q``-Zeilberger proves identities with ``q`` **transcendental**. Setting
/// ``q = ζ_d`` is a separate step with its own hypotheses, and specialising at
/// a point where a denominator vanishes produces a confidently wrong statement.
/// This object is that step, taken as a decision:
///
/// * :attr:`status` ``== "specializes"`` — proved. Every ``a_i(q**n)`` and
///   every ``S(n+i)`` was shown to have non-negative ``Φ_d``-adic valuation, so
///   the specialisation map is defined on all of them, and
///   ``Σ_i a_i(ζ**n)·S_ζ(n+i) = 0`` in ``Q(ζ_d)`` — re-checked in exact
///   cyclotomic arithmetic before this object was built.
/// * ``"obstructed"`` — a pole at ``ζ_d`` was **exhibited**. No specialised
///   value is offered. This is not a proof that the specialised identity is
///   false, only that this route to it is blocked.
/// * ``"unknown"`` — nothing follows.
///
/// Three further things are reported rather than hidden, because each of them
/// makes a true verdict mean less than it looks:
/// :attr:`is_vacuous` (every coefficient died, so the recurrence is ``0 = 0``),
/// :attr:`leading_coefficient_survives` (``False`` means the recurrence no
/// longer determines the last value), and :attr:`support_shrinks` (``q``-Lucas
/// killed terms the generic identity needs — ``[2;1]_q = 1 + q`` is non-zero in
/// ``Q(q)`` and zero at ``ζ_2``).
///
/// :meth:`sum_valuation` is the ``q``-supercongruence quantity: it is the exact
/// integer ``v`` with ``Φ_d(q)**v`` dividing ``S(n)`` and ``Φ_d(q)**(v+1)`` not.
#[pyclass(name = "QRootOfUnitySpecialization")]
struct PyQRootOfUnitySpecialization {
    spec: CoreQRootOfUnitySpecialization,
    pool: Py<PyExprPool>,
    q_id: ExprId,
}

impl PyQRootOfUnitySpecialization {
    fn poly_to_expr(
        &self,
        py: Python<'_>,
        p: &alkahest_core::matrix::normal_form::RatUniPoly,
    ) -> PyExpr {
        let pool = self.pool.borrow(py);
        let id = alkahest_core::holonomic::hyperterm::ratuni_to_expr(&pool.inner, self.q_id, p);
        PyExpr {
            id,
            pool: self.pool.clone_ref(py),
        }
    }

    fn checked_index(&self, i: usize) -> PyResult<usize> {
        if !self.spec.specializes() {
            return Err(PyValueError::new_err(format!(
                "the specialisation is \"{}\", so no specialised value exists: {}",
                self.spec.status.tag(),
                self.spec.status.reason()
            )));
        }
        if i >= self.spec.sums.len() {
            return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                "shift index {i} is out of range for a recurrence of order {}",
                self.spec.sums.len().saturating_sub(1)
            )));
        }
        Ok(i)
    }
}

#[pymethods]
impl PyQRootOfUnitySpecialization {
    /// The order ``d`` of the root of unity.
    #[getter]
    fn d(&self) -> u32 {
        self.spec.d
    }

    /// The index ``n`` the verdict is about; the recurrence relates
    /// ``n … n + order``.
    #[getter]
    fn n(&self) -> i64 {
        self.spec.n0
    }

    /// ``"specializes"``, ``"obstructed"`` or ``"unknown"``.
    #[getter]
    fn status(&self) -> &'static str {
        self.spec.status.tag()
    }

    /// Whether a specialised recurrence may be claimed at all.
    #[getter]
    fn specializes(&self) -> bool {
        self.spec.specializes()
    }

    /// Why the verdict came out as it did; ``""`` when it specialises.
    #[getter]
    fn reason(&self) -> String {
        self.spec.status.reason().to_string()
    }

    /// Whether the specialised recurrence is ``0 = 0``.
    ///
    /// ``True`` means every ``a_i(ζ**n)`` vanished. The statement is still a
    /// theorem; it simply constrains nothing, and reading :attr:`specializes`
    /// without reading this would be claiming more than there is.
    #[getter]
    fn is_vacuous(&self) -> bool {
        self.spec.is_vacuous()
    }

    /// Whether the leading coefficient ``a_J(ζ**n)`` survives, i.e. whether the
    /// specialised recurrence still determines ``S_ζ(n+J)``.
    #[getter]
    fn leading_coefficient_survives(&self) -> bool {
        self.spec.leading_coefficient_survives()
    }

    /// Whether ``S_ζ`` is also the sum of the *specialised summands*.
    ///
    /// ``False`` means some summand inside the window has a pole at ``ζ_d``:
    /// :meth:`sum_value` is still the correct image of the exact ``Q(q)`` sum,
    /// but writing it as ``Σ_k F_ζ(n,k)`` would be writing down an undefined
    /// expression.
    #[getter]
    fn is_termwise_regular(&self) -> bool {
        self.spec.is_termwise_regular()
    }

    /// Whether ``q``-Lucas killed at least one term the generic identity needs.
    #[getter]
    fn support_shrinks(&self) -> bool {
        self.spec.support_shrinks()
    }

    /// The proved generic support window ``(lo, hi)`` in ``k`` at this ``n``,
    /// or ``None`` when it was not established.
    #[getter]
    fn window(&self) -> Option<(i64, i64)> {
        self.spec.window
    }

    /// The ``k`` inside that window at which the summand is **still non-zero**
    /// at ``ζ_d`` — the effective window, which ``q``-Lucas can shrink.
    #[getter]
    fn effective_support(&self) -> Vec<i64> {
        self.spec.effective_support.clone()
    }

    /// Hypotheses and caveats this verdict does not discharge, as plain strings.
    #[getter]
    fn side_conditions(&self) -> Vec<String> {
        self.spec.side_conditions()
    }

    /// ``Φ_d(q)`` — the cyclotomic polynomial the arithmetic is modulo.
    ///
    /// Exposed so a caller can redo the whole check by hand: two elements of
    /// ``Q(ζ_d)`` are equal exactly when their canonical representatives (what
    /// :meth:`sum_value` returns, of degree ``< φ(d)``) are equal.
    fn modulus(&self, py: Python<'_>) -> PyExpr {
        self.poly_to_expr(py, self.spec.field.modulus())
    }

    /// ``S_ζ(n + i)`` — the specialised sum, as its canonical representative in
    /// ``Q[q]`` of degree ``< φ(d)``.
    ///
    /// Raises :exc:`ValueError` unless the verdict is ``"specializes"``: an
    /// obstructed specialisation has no value to report, and returning one
    /// anyway is exactly the mistake this class exists to prevent.
    #[pyo3(signature = (i = 0))]
    fn sum_value(&self, py: Python<'_>, i: usize) -> PyResult<PyExpr> {
        let i = self.checked_index(i)?;
        Ok(self.poly_to_expr(py, &self.spec.sums[i].poly))
    }

    /// ``a_i(ζ**n)`` — the specialised recurrence coefficient.
    #[pyo3(signature = (i = 0))]
    fn coefficient(&self, py: Python<'_>, i: usize) -> PyResult<PyExpr> {
        let i = self.checked_index(i)?;
        Ok(self.poly_to_expr(py, &self.spec.coeffs[i].poly))
    }

    /// ``v_{Φ_d}(S(n + i))`` — the exact ``Φ_d``-adic valuation of the
    /// **generic** sum, or ``None`` when ``S(n+i)`` is identically zero.
    ///
    /// This is the ``q``-supercongruence statement in its exact form:
    /// ``v >= r`` is precisely ``Φ_d(q)**r`` divides ``S(n+i)``, and ``v < 0``
    /// is the pole that obstructs specialisation. Available even when the
    /// verdict is ``"obstructed"`` — a negative valuation *is* the obstruction.
    #[pyo3(signature = (i = 0))]
    fn sum_valuation(&self, i: usize) -> PyResult<Option<i64>> {
        self.spec.sum_valuations.get(i).copied().ok_or_else(|| {
            pyo3::exceptions::PyIndexError::new_err(format!("shift index {i} is out of range"))
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "QRootOfUnitySpecialization(d={}, n={}, status={}{}{})",
            self.spec.d,
            self.spec.n0,
            self.spec.status.tag(),
            if self.spec.is_vacuous() {
                ", vacuous"
            } else if self.spec.specializes() && !self.spec.leading_coefficient_survives() {
                ", leading coefficient vanishes"
            } else {
                ""
            },
            if self.spec.support_shrinks() {
                ", support shrinks"
            } else {
                ""
            }
        )
    }
}

/// `alkahest.experimental.cyclotomic_polynomial(pool, d, var=None) -> Expr`
///
/// The ``d``-th cyclotomic polynomial ``Φ_d(q)``, monic of degree ``φ(d)``,
/// with exact integer coefficients.
///
/// This is the modulus the root-of-unity machinery works over: ``Φ_d`` is
/// irreducible over ``Q``, so for a polynomial ``p`` the statement
/// ``p(ζ_d) = 0`` is *exactly* the divisibility ``Φ_d | p``, which is how
/// :meth:`~alkahest.experimental.QZeilbergerCertificate.specialize_at_root_of_unity`
/// decides its hypotheses without evaluating anything numerically.
///
/// ``var`` names the variable; it defaults to a symbol called ``q``.
#[pyfunction]
#[pyo3(name = "cyclotomic_polynomial", signature = (pool, d, var = None))]
fn py_cyclotomic_polynomial(
    py: Python<'_>,
    pool: Py<PyExprPool>,
    d: u32,
    var: Option<PyRef<PyExpr>>,
) -> PyResult<PyExpr> {
    same_pool!("cyclotomic_polynomial"; pool, var);
    if d == 0 {
        return Err(PyValueError::new_err(
            "the order of a root of unity must be at least 1",
        ));
    }
    if d > alkahest_core::holonomic::qzeil::MAX_CYCLOTOMIC_ORDER {
        return Err(PyValueError::new_err(format!(
            "the order must be at most {}, got {d}",
            alkahest_core::holonomic::qzeil::MAX_CYCLOTOMIC_ORDER
        )));
    }
    let phi = core_cyclotomic_polynomial(d);
    let id = {
        let p = pool.borrow(py);
        let v = match &var {
            Some(v) => v.id,
            None => p.inner.symbol("q", alkahest_core::kernel::Domain::Real),
        };
        alkahest_core::holonomic::hyperterm::ratuni_to_expr(&p.inner, v, &phi)
    };
    Ok(PyExpr {
        id,
        pool: pool.clone_ref(py),
    })
}

fn q_holonomic_error_to_py(e: CoreQHolonomicError, mut side: SideChannel) -> PyErr {
    Python::attach(|py| {
        if let Some(err) = side.budget_err(py) {
            return err;
        }
        let exc_type = py.get_type::<PyHolonomicError>();
        make_structured_err(py, &exc_type, &e)
    })
}

/// `alkahest.experimental.q_zeilberger(term, q, n, k, *, max_order=3, max_degree=6, minimal=False, n_min=0) -> QZeilbergerCertificate`
///
/// ``q``-Zeilberger's algorithm: a **verified** ``q``-recurrence for a
/// ``q``-hypergeometric term ``F(n, k)``, plus a verdict on whether it carries
/// over to the sum.
///
/// The supported class, enforced by the parser rather than assumed:
///
/// ```text
/// F(n,k) = R(q**n, q**k) · z**k · w**n · q**(A*k² + B*n*k + C*n² + D*k + E*n)
///          · Π_j qpochhammer(u_j, d_j, v_j)**e_j
/// ```
///
/// written with the function heads ``pool.func("qbinomial", [N, K])`` (the
/// Gaussian binomial) and ``pool.func("qpochhammer", [u, d, v])`` (meaning
/// ``(q**u; q**d)_v``), powers of ``q`` whose exponent is a degree-≤2
/// polynomial in ``n`` and ``k``, powers with a base free of ``n`` and ``k``,
/// and any rational function of ``q``, ``q**n``, ``q**k``.
///
/// Anything else raises :exc:`alkahest.HolonomicError` rather than being
/// answered: ``E-HOLO-020`` outside the class (a bare ``n`` or ``k``, a
/// ``gamma``, a ``sin``), ``E-HOLO-021`` when the bounded search is exhausted,
/// ``E-HOLO-023`` for a malformed call, and ``E-HOLO-024`` for an input that
/// looks like the class but whose shift quotient is not rational — the
/// canonical case being a ``q``-Pochhammer whose first argument shifts by
/// something its base does not divide, e.g. ``(q; q**2)_k`` under ``k ↦ k+1``.
///
/// ``n_min`` is the smallest ``n`` the boundary verdict is asserted for; it
/// defaults to ``0`` and is echoed in
/// :attr:`~alkahest.experimental.QZeilbergerCertificate.side_conditions`.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(
    name = "q_zeilberger",
    signature = (term, q, n, k, *, max_order = 3, max_degree = 6, minimal = false, n_min = 0)
)]
fn py_q_zeilberger(
    py: Python<'_>,
    term: PyRef<PyExpr>,
    q: PyRef<PyExpr>,
    n: PyRef<PyExpr>,
    k: PyRef<PyExpr>,
    max_order: usize,
    max_degree: usize,
    minimal: bool,
    n_min: i64,
) -> PyResult<PyQZeilbergerCertificate> {
    same_pool!("q_zeilberger"; term, q, n, k);
    let pool_py = term.pool.clone_ref(py);
    let opts = CoreQZeilbergerOpts {
        max_order,
        max_degree,
        search: if minimal {
            CoreOrderSearch::MinimalOrder
        } else {
            CoreOrderSearch::CostOrdered
        },
        n_min,
    };
    let (cert, derivation) = {
        let pool = pool_py.borrow(py);
        guard_depth_all(&pool.inner, &[term.id, q.id, n.id, k.id])?;
        let (derived, side) =
            core_call(|| core_q_zeilberger(term.id, q.id, n.id, k.id, &pool.inner, &opts));
        let derived = derived.map_err(|e| q_holonomic_error_to_py(e, side))?;
        let derivation = derived.log.display_with(&pool.inner).to_string();
        (derived.value, derivation)
    };
    Ok(PyQZeilbergerCertificate {
        order: cert.report.result.order,
        order_is_minimal: cert.report.order_is_minimal,
        probes: cert.report.probes,
        coeff_ids: cert.report.result.coeffs.clone(),
        certificate_id: cert.report.result.certificate,
        pool: pool_py,
        derivation,
        q_id: q.id,
        cert,
        n_min,
    })
}

// ---------------------------------------------------------------------------
// M4 — double-sum (Apagodu–Zeilberger) creative telescoping
// ---------------------------------------------------------------------------

fn telescoping2d_error_to_py(e: CoreTelescoping2dError, mut side: SideChannel) -> PyErr {
    Python::attach(|py| {
        if let Some(err) = side.budget_err(py) {
            return err;
        }
        let exc_type = py.get_type::<PyHolonomicError>();
        make_structured_err(py, &exc_type, &e)
    })
}

fn format_rect_range(pool: &ExprPool, lo: ExprId, hi: ExprId, var: &str) -> String {
    format!("{var} = {}..{}", pool.display(lo), pool.display(hi))
}

/// A **verified** double-sum creative-telescoping certificate, returned by
/// :func:`alkahest.experimental.telescope2d`.
///
/// Carries the recurrence coefficients ``a_0(n), …, a_J(n)`` and two rational
/// certificates ``cert1``, ``cert2`` satisfying, as an exact identity in
/// ``Q(n,j,k)``,
///
/// ``Σ_i a_i(n)·F(n+i,j,k) = Δ_j G_1 + Δ_k G_2``,
/// ``G_1 = cert1·F``, ``G_2 = cert2·F``.
///
/// That identity is re-checked exactly before this object is constructed. It
/// says nothing on its own about ``S(n) = Σ_j Σ_k F(n,j,k)`` over a stated
/// rectangle — call :meth:`boundary_status` to decide that, separately, the
/// same three-valued discipline as :class:`~alkahest.ZeilbergerCertificate`
/// uses for the single-sum case.
///
/// This is a genuinely scoped-down engine, not a full Wegschaider reduction:
/// see the module docs in ``alkahest_cas::holonomic::telescoping2d`` (Rust)
/// for exactly what proper hypergeometric class, ansatz degree budget,
/// certificate-denominator ansatz and boundary restrictions (constant
/// rectangles only) it operates under.
#[pyclass(name = "Telescoping2dCertificate")]
struct PyTelescoping2dCertificate {
    order: usize,
    coeff_ids: Vec<ExprId>,
    cert1_id: ExprId,
    cert2_id: ExprId,
    pool: Py<PyExprPool>,
    term_id: ExprId,
    n_id: ExprId,
    j_id: ExprId,
    k_id: ExprId,
    result: CoreTelescoping2dResult,
}

#[pymethods]
impl PyTelescoping2dCertificate {
    /// Recurrence order ``J``; ``len(coeffs) == order + 1``.
    #[getter]
    fn order(&self) -> usize {
        self.order
    }

    /// ``[a_0(n), …, a_J(n)]`` — polynomial coefficients of the recurrence.
    #[getter]
    fn coeffs(&self, py: Python<'_>) -> Vec<PyExpr> {
        self.coeff_ids
            .iter()
            .map(|&id| PyExpr {
                id,
                pool: self.pool.clone_ref(py),
            })
            .collect()
    }

    /// ``c_1(n,j,k)``, with ``G_1 = c_1·F``.
    #[getter]
    fn cert1(&self, py: Python<'_>) -> PyExpr {
        let _ = py;
        PyExpr {
            id: self.cert1_id,
            pool: self.pool.clone_ref(py),
        }
    }

    /// ``c_2(n,j,k)``, with ``G_2 = c_2·F``.
    #[getter]
    fn cert2(&self, py: Python<'_>) -> PyExpr {
        let _ = py;
        PyExpr {
            id: self.cert2_id,
            pool: self.pool.clone_ref(py),
        }
    }

    /// Decide the boundary hypothesis for the double sum
    /// ``S(n) = Σ_{j=j_lo}^{j_hi} Σ_{k=k_lo}^{k_hi} F(n,j,k)``.
    ///
    /// ``j_lo, j_hi, k_lo, k_hi`` must be **integer constants** (``Expr`` or
    /// plain ``int``) — not expressions in ``n``. This is a real limitation,
    /// not unfinished polish: see the Rust module docs for
    /// ``telescoping2d::boundary`` for why, and for the standard workaround
    /// (a fixed bound safely larger than the true combinatorial support) when
    /// the natural range is `n`-dependent, e.g. ``j = 0..n``.
    ///
    /// Returns a ``dict`` with keys ``status`` (``"vanishes"``, ``"nonzero"``
    /// or ``"unknown"`` — though this version never produces ``"nonzero"``,
    /// see the class docs), ``implies_sum_recurrence`` and
    /// ``side_conditions``.
    #[pyo3(signature = (j_lo, j_hi, k_lo, k_hi))]
    fn boundary_status(
        &self,
        py: Python<'_>,
        j_lo: &Bound<'_, PyAny>,
        j_hi: &Bound<'_, PyAny>,
        k_lo: &Bound<'_, PyAny>,
        k_hi: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyDict>> {
        let jlo = coerce_limit(py, &self.pool, j_lo, "j_lo")?;
        let jhi = coerce_limit(py, &self.pool, j_hi, "j_hi")?;
        let klo = coerce_limit(py, &self.pool, k_lo, "k_lo")?;
        let khi = coerce_limit(py, &self.pool, k_hi, "k_hi")?;
        let (status, j_range, k_range) = {
            let pool = self.pool.borrow(py);
            let status = core_boundary_status_2d(
                &self.result,
                self.term_id,
                self.n_id,
                self.j_id,
                self.k_id,
                (jlo, jhi),
                (klo, khi),
                &pool.inner,
            );
            (
                status,
                format_rect_range(&pool.inner, jlo, jhi, "j"),
                format_rect_range(&pool.inner, klo, khi, "k"),
            )
        };
        let out = PyDict::new(py);
        out.set_item("status", status.tag())?;
        out.set_item("implies_sum_recurrence", status.implies_sum_recurrence())?;
        out.set_item(
            "side_conditions",
            status.side_conditions(&j_range, &k_range),
        )?;
        Ok(out.unbind())
    }

    fn __repr__(&self, py: Python<'_>) -> String {
        let pool = self.pool.borrow(py);
        let coeffs: Vec<String> = self
            .coeff_ids
            .iter()
            .map(|&id| pool.inner.display(id).to_string())
            .collect();
        format!(
            "Telescoping2dCertificate(order={}, coeffs=[{}], cert1={}, cert2={})",
            self.order,
            coeffs.join(", "),
            pool.inner.display(self.cert1_id),
            pool.inner.display(self.cert2_id)
        )
    }
}

/// `alkahest.experimental.telescope2d(term, n, j, k, *, max_order=2, max_a_degree=2, max_cert_degree=3) -> Telescoping2dCertificate`
///
/// Double-sum creative telescoping (Apagodu–Zeilberger) for a proper
/// hypergeometric term ``F(n, j, k)`` — the two-bound-index generalization of
/// :func:`alkahest.zeilberger`. Returns a **verified** certificate: the
/// identity ``Σ_i a_i(n)·F(n+i,j,k) = Δ_j G_1 + Δ_k G_2`` is re-checked
/// exactly in ``Q(n,j,k)`` before it is returned.
///
/// The supported class: rational prefactor times ``z_j**j·z_k**k·w**n`` times
/// ``gamma(a*n+b*j+c*k+d)**e`` factors with integer ``a, b, c`` (also reached
/// via ``factorial``, ``binomial``, ``pochhammer``) — exactly
/// :func:`alkahest.zeilberger`'s class, generalized from two indices to
/// three. No more than two bound indices, and no general Wegschaider
/// reduction; see the class docs and the Rust module docs
/// (``alkahest_cas::holonomic::telescoping2d``) for the full, honestly-stated
/// scope.
///
/// ``max_order``, ``max_a_degree`` (degree bound on each ``a_i(n)``) and
/// ``max_cert_degree`` (box degree bound, in each of ``n, j, k``
/// independently, on the two certificate numerators) are genuine upper
/// bounds on a plain ascending search — raising them admits harder inputs.
/// Raises :exc:`alkahest.HolonomicError` (``E-HOLO-040`` outside the
/// supported class, ``E-HOLO-041`` when the bounded search is exhausted,
/// ``E-HOLO-042`` for a malformed call) rather than guessing.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(
    name = "telescope2d",
    signature = (term, n, j, k, *, max_order = 2, max_a_degree = 2, max_cert_degree = 3)
)]
fn py_telescope2d(
    py: Python<'_>,
    term: PyRef<PyExpr>,
    n: PyRef<PyExpr>,
    j: PyRef<PyExpr>,
    k: PyRef<PyExpr>,
    max_order: usize,
    max_a_degree: usize,
    max_cert_degree: usize,
) -> PyResult<PyTelescoping2dCertificate> {
    same_pool!("telescope2d"; term, n, j, k);
    let pool_py = term.pool.clone_ref(py);
    let opts = CoreTelescoping2dOpts {
        max_order,
        max_a_degree,
        max_cert_degree,
    };
    let result = {
        let pool = pool_py.borrow(py);
        guard_depth_all(&pool.inner, &[term.id, n.id, j.id, k.id])?;
        let (r, side) =
            core_call(|| core_telescope2d_search(term.id, n.id, j.id, k.id, &pool.inner, &opts));
        r.map_err(|e| telescoping2d_error_to_py(e, side))?
    };
    Ok(PyTelescoping2dCertificate {
        order: result.order,
        coeff_ids: result.coeffs.clone(),
        cert1_id: result.cert1,
        cert2_id: result.cert2,
        pool: pool_py,
        term_id: term.id,
        n_id: n.id,
        j_id: j.id,
        k_id: k.id,
        result,
    })
}

/// A **verified** `m`-bound-index creative-telescoping certificate, returned
/// by :func:`alkahest.experimental.telescope_md`. The general form of
/// :class:`Telescoping2dCertificate` (`m = 2` is that class's special case,
/// unchanged and still returned by :func:`~alkahest.experimental.telescope2d`
/// itself).
///
/// Carries the recurrence coefficients ``a_0(n), …, a_J(n)`` and `m` rational
/// certificates ``c_1, …, c_m`` satisfying, as an exact identity in
/// ``Q(n, x_1, …, x_m)``, ``Σ_i a_i(n)·F(n+i,x) = Σ_t Δ_t(c_t·F)``. That
/// identity is re-checked exactly before this object is constructed. It says
/// nothing on its own about the `m`-fold sum over a stated box — call
/// :meth:`boundary_status` to decide that, separately.
///
/// See the Rust module docs (``alkahest_cas::holonomic::telescoping2d``) for
/// the complete, honestly-stated scope: proper hypergeometric summands only,
/// no general Wegschaider reduction, a fixed (non-minimal) certificate
/// denominator, constant-box-only boundary analysis, and the resource
/// ceilings (`MAX_ANSATZ_UNKNOWNS`, `MAX_CUMULATIVE_LARGE_PROBE_UNKNOWNS`)
/// that keep a search with no certificate in reach a fast, honest refusal
/// rather than an unbounded computation.
#[pyclass(name = "TelescopingMdCertificate")]
struct PyTelescopingMdCertificate {
    order: usize,
    coeff_ids: Vec<ExprId>,
    cert_ids: Vec<ExprId>,
    pool: Py<PyExprPool>,
    term_id: ExprId,
    n_id: ExprId,
    index_ids: Vec<ExprId>,
    result: CoreTelescopingMdResult,
}

#[pymethods]
impl PyTelescopingMdCertificate {
    /// Recurrence order ``J``; ``len(coeffs()) == order + 1``.
    #[getter]
    fn order(&self) -> usize {
        self.order
    }

    /// ``[a_0(n), …, a_J(n)]`` — polynomial coefficients of the recurrence.
    fn coeffs(&self, py: Python<'_>) -> Vec<PyExpr> {
        self.coeff_ids
            .iter()
            .map(|&id| PyExpr {
                id,
                pool: self.pool.clone_ref(py),
            })
            .collect()
    }

    /// ``[c_1(n,x), …, c_m(n,x)]``, one per bound index in the order they
    /// were supplied to :func:`~alkahest.experimental.telescope_md`.
    fn certs(&self, py: Python<'_>) -> Vec<PyExpr> {
        self.cert_ids
            .iter()
            .map(|&id| PyExpr {
                id,
                pool: self.pool.clone_ref(py),
            })
            .collect()
    }

    /// Decide the boundary hypothesis for the `m`-fold sum
    /// ``S(n) = Σ_{x_1} … Σ_{x_m} F(n,x)`` over the box
    /// ``x_t = limits[t][0] .. limits[t][1]``.
    ///
    /// ``limits`` must have exactly one ``(lo, hi)`` pair per bound index,
    /// in the same order they were supplied to
    /// :func:`~alkahest.experimental.telescope_md`; each bound is an
    /// **integer constant** (``Expr`` or plain ``int``), never an expression
    /// in ``n`` — see the Rust module docs for
    /// ``telescoping2d::boundary`` for why, and for the standard workaround
    /// when the natural range is `n`-dependent.
    ///
    /// Returns a ``dict`` with keys ``status`` (``"vanishes"``, ``"nonzero"``
    /// or ``"unknown"`` — though this version never produces ``"nonzero"``,
    /// see the class docs), ``implies_sum_recurrence`` and
    /// ``side_conditions``.
    #[pyo3(signature = (limits))]
    fn boundary_status(
        &self,
        py: Python<'_>,
        limits: Vec<(Bound<'_, PyAny>, Bound<'_, PyAny>)>,
    ) -> PyResult<Py<PyDict>> {
        if limits.len() != self.index_ids.len() {
            return Err(PyValueError::new_err(format!(
                "expected {} (lo, hi) limit pairs, one per bound index, got {}",
                self.index_ids.len(),
                limits.len()
            )));
        }
        let mut coerced: Vec<(ExprId, ExprId)> = Vec::with_capacity(limits.len());
        for (i, (lo, hi)) in limits.iter().enumerate() {
            let lo_id = coerce_limit(py, &self.pool, lo, &format!("limits[{i}][0]"))?;
            let hi_id = coerce_limit(py, &self.pool, hi, &format!("limits[{i}][1]"))?;
            coerced.push((lo_id, hi_id));
        }
        let (status, ranges) = {
            let pool = self.pool.borrow(py);
            let status = core_boundary_status_md(
                &self.result,
                self.term_id,
                self.n_id,
                &self.index_ids,
                &coerced,
                &pool.inner,
            );
            let ranges: Vec<String> = self
                .index_ids
                .iter()
                .zip(coerced.iter())
                .map(|(&idx, &(lo, hi))| {
                    format!(
                        "{} = {}..{}",
                        pool.inner.display(idx),
                        pool.inner.display(lo),
                        pool.inner.display(hi)
                    )
                })
                .collect();
            (status, ranges)
        };
        let out = PyDict::new(py);
        out.set_item("status", status.tag())?;
        out.set_item("implies_sum_recurrence", status.implies_sum_recurrence())?;
        out.set_item("side_conditions", status.side_conditions(&ranges))?;
        Ok(out.unbind())
    }

    fn __repr__(&self, py: Python<'_>) -> String {
        let pool = self.pool.borrow(py);
        let coeffs: Vec<String> = self
            .coeff_ids
            .iter()
            .map(|&id| pool.inner.display(id).to_string())
            .collect();
        let certs: Vec<String> = self
            .cert_ids
            .iter()
            .map(|&id| pool.inner.display(id).to_string())
            .collect();
        format!(
            "TelescopingMdCertificate(order={}, coeffs=[{}], certs=[{}])",
            self.order,
            coeffs.join(", "),
            certs.join(", ")
        )
    }
}

/// `alkahest.experimental.telescope_md(term, n, indices, *, max_order=2, max_a_degree=2, max_cert_degree=2) -> TelescopingMdCertificate`
///
/// Creative telescoping (Apagodu–Zeilberger) for a proper hypergeometric term
/// ``F(n, x_1, …, x_m)`` with an arbitrary number `m ≥ 1` of bound indices —
/// the general form of :func:`telescope2d` (`m = 2`), which remains the
/// semver-stable special case with its own dedicated function. Returns a
/// **verified** certificate: the identity
/// ``Σ_i a_i(n)·F(n+i,x) = Σ_t Δ_t(c_t·F)`` is re-checked exactly in
/// ``Q(n,x_1,…,x_m)`` before it is returned.
///
/// ``indices`` is the list of bound-index symbols ``[x_1, …, x_m]``, in the
/// order the returned certificate's ``certs()`` and any
/// :meth:`~alkahest.experimental.TelescopingMdCertificate.boundary_status`
/// call use. The supported summand class, the certificate ansatz's degree
/// budget, the fixed (non-minimal) certificate denominator and the
/// constant-box-only boundary analysis are exactly :func:`telescope2d`'s,
/// generalized from two indices to `m`; see the Rust module docs
/// (``alkahest_cas::holonomic::telescoping2d``) for the complete, honestly-
/// stated scope, including the resource ceilings that keep a search with no
/// certificate in reach a fast refusal rather than an unbounded computation
/// as `m` or `max_cert_degree` grow — raising `m` or the certificate degree
/// bound grows the search space (and the risk of hitting those ceilings)
/// much faster than in the two-index case.
///
/// Raises :exc:`alkahest.HolonomicError` (``E-HOLO-040`` outside the
/// supported class, ``E-HOLO-041`` when the bounded search is exhausted —
/// including when a resource ceiling, not genuine non-existence, is the
/// reason — ``E-HOLO-042`` for a malformed call, e.g. an empty ``indices``
/// or a repeated symbol) rather than guessing.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(
    name = "telescope_md",
    signature = (term, n, indices, *, max_order = 2, max_a_degree = 2, max_cert_degree = 2)
)]
fn py_telescope_md(
    py: Python<'_>,
    term: PyRef<PyExpr>,
    n: PyRef<PyExpr>,
    indices: Vec<PyRef<PyExpr>>,
    max_order: usize,
    max_a_degree: usize,
    max_cert_degree: usize,
) -> PyResult<PyTelescopingMdCertificate> {
    same_pool!("telescope_md"; term, n, indices);
    let pool_py = term.pool.clone_ref(py);
    let index_ids: Vec<ExprId> = indices.iter().map(|e| e.id).collect();
    let opts = CoreTelescopingMdOpts {
        max_order,
        max_a_degree,
        max_cert_degree,
    };
    let result = {
        let pool = pool_py.borrow(py);
        guard_depth_all(&pool.inner, &[term.id, n.id])?;
        for e in &indices {
            guard_depth(&pool.inner, e.id)?;
        }
        let (r, side) =
            core_call(|| core_telescope_md_search(term.id, n.id, &index_ids, &pool.inner, &opts));
        r.map_err(|e| telescoping2d_error_to_py(e, side))?
    };
    Ok(PyTelescopingMdCertificate {
        order: result.order,
        coeff_ids: result.coeffs.clone(),
        cert_ids: result.certs.clone(),
        pool: pool_py,
        term_id: term.id,
        n_id: n.id,
        index_ids,
        result,
    })
}

// ---------------------------------------------------------------------------
// P1 item 10 — asymptotic expansion at scale
// ---------------------------------------------------------------------------

/// An asymptotic expansion together with the evidence for it.
///
/// `terms` is ordered most-significant first, so the claim is
/// ``f ~ terms[0] + terms[1] + …``. The remaining fields exist so a caller can
/// audit *why* it should believe that: which hypotheses were mechanically
/// checked versus merely assumed, and how the truncated expansion compared
/// against an independently computed reference.
#[pyclass(name = "AsymptoticReport")]
struct PyAsymptoticReport {
    method: String,
    term_ids: Vec<ExprId>,
    rigor: String,
    hypotheses: Vec<(String, String)>,
    verification: Vec<(f64, f64, f64, f64)>,
    derivation: Vec<String>,
    pool: Py<PyExprPool>,
}

#[pymethods]
impl PyAsymptoticReport {
    /// Name of the method that produced the expansion.
    #[getter]
    fn method(&self) -> String {
        self.method.clone()
    }

    /// Ordered terms, most significant first.
    #[getter]
    fn terms(&self, py: Python<'_>) -> Vec<PyExpr> {
        self.term_ids
            .iter()
            .map(|&id| PyExpr {
                id,
                pool: self.pool.clone_ref(py),
            })
            .collect()
    }

    /// The most significant term.
    #[getter]
    fn leading(&self, py: Python<'_>) -> Option<PyExpr> {
        self.term_ids.first().map(|&id| PyExpr {
            id,
            pool: self.pool.clone_ref(py),
        })
    }

    /// ``"proved"`` or ``"numerically_consistent"`` — how much of the result
    /// the implemented method actually establishes.
    #[getter]
    fn rigor(&self) -> String {
        self.rigor.clone()
    }

    /// ``[(status, statement)]`` with status ``"checked"`` or ``"assumed"``.
    #[getter]
    fn hypotheses(&self) -> Vec<(String, String)> {
        self.hypotheses.clone()
    }

    /// True when every listed hypothesis was mechanically checked.
    #[getter]
    fn all_hypotheses_checked(&self) -> bool {
        self.hypotheses.iter().all(|(s, _)| s == "checked")
    }

    /// ``[(at, reference, approximation, relative_error)]`` from the gate.
    #[getter]
    fn verification(&self) -> Vec<(f64, f64, f64, f64)> {
        self.verification.clone()
    }

    /// Worst relative error observed by the numeric gate.
    #[getter]
    fn max_relative_error(&self) -> Option<f64> {
        self.verification
            .iter()
            .map(|v| v.3)
            .fold(None, |acc, e| Some(acc.map_or(e, |a: f64| f64::max(a, e))))
    }

    /// Ordered, human-readable derivation log.
    #[getter]
    fn derivation(&self) -> Vec<String> {
        self.derivation.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "AsymptoticReport(method={:?}, terms={}, rigor={:?})",
            self.method,
            self.term_ids.len(),
            self.rigor
        )
    }
}

/// `alkahest.euler_maclaurin(summand, k, a, n, *, corrections=2) -> AsymptoticReport`
///
/// Asymptotic expansion of ``Σ_{k=a}^{n} f(k)`` as ``n → ∞`` by the
/// Euler–Maclaurin formula. For ``f(k) = 1/k`` this recovers
/// ``H_n ~ log n + γ + 1/(2n) − 1/(12n²) + …``.
///
/// The additive constant (γ above) is **not** determined by Euler–Maclaurin
/// from the ``n``-side terms; it is fitted numerically from the exact sum and
/// the returned report says so — ``rigor`` is ``"numerically_consistent"`` and
/// the fitted constant appears as an explicitly assumed hypothesis.
///
/// Raises :exc:`alkahest.AsymptoticError` rather than guessing when the
/// summand has no symbolic antiderivative or no term survives the numeric gate.
#[pyfunction]
#[pyo3(name = "euler_maclaurin", signature = (summand, k, a, n, *, corrections = 2))]
fn py_euler_maclaurin(
    py: Python<'_>,
    summand: PyRef<PyExpr>,
    k: PyRef<PyExpr>,
    a: i64,
    n: PyRef<PyExpr>,
    corrections: usize,
) -> PyResult<PyAsymptoticReport> {
    same_pool!("euler_maclaurin"; summand, k, n);
    let pool_py = summand.pool.clone_ref(py);
    let r = {
        let pool = pool_py.borrow(py);
        guard_depth_all(&pool.inner, &[summand.id, k.id, n.id])?;
        core_euler_maclaurin(summand.id, k.id, a, n.id, corrections, &pool.inner)
            .map_err(asymptotic_error_to_py)?
    };
    Ok(PyAsymptoticReport {
        method: r.method.to_string(),
        term_ids: r.terms.clone(),
        rigor: r.rigor.tag().to_string(),
        hypotheses: r
            .hypotheses
            .iter()
            .map(|h| (h.status.tag().to_string(), h.statement.clone()))
            .collect(),
        verification: r
            .verification
            .iter()
            .map(|v| (v.at, v.reference, v.approximation, v.relative_error))
            .collect(),
        derivation: r.derivation.clone(),
        pool: pool_py,
    })
}

/// `alkahest.experimental.coefficient_asymptotics(gf, z, n) -> AsymptoticReport`
///
/// Growth of ``[zⁿ] f(z)`` for a rational generating function, by singularity
/// analysis: the coefficient asymptotics are governed by the pole of smallest
/// modulus. ``1/(1 - z - z²)`` gives the Fibonacci growth ``φⁿ/√5``.
///
/// Declines (:exc:`alkahest.AsymptoticError`) rather than guessing when the
/// dominant singularity is not unique — several poles of equal modulus make the
/// coefficients oscillate and no single power-law term describes them — when it
/// is complex, or when the input is not rational.
#[pyfunction]
#[pyo3(name = "coefficient_asymptotics", signature = (gf, z, n))]
fn py_coefficient_asymptotics(
    py: Python<'_>,
    gf: PyRef<PyExpr>,
    z: PyRef<PyExpr>,
    n: PyRef<PyExpr>,
) -> PyResult<PyAsymptoticReport> {
    same_pool!("coefficient_asymptotics"; gf, z, n);
    let pool_py = gf.pool.clone_ref(py);
    let r = {
        let pool = pool_py.borrow(py);
        guard_depth_all(&pool.inner, &[gf.id, z.id, n.id])?;
        core_coefficient_asymptotics(gf.id, z.id, n.id, &pool.inner)
            .map_err(asymptotic_error_to_py)?
    };
    Ok(PyAsymptoticReport {
        method: r.method.to_string(),
        term_ids: r.terms.clone(),
        rigor: r.rigor.tag().to_string(),
        hypotheses: r
            .hypotheses
            .iter()
            .map(|h| (h.status.tag().to_string(), h.statement.clone()))
            .collect(),
        verification: r
            .verification
            .iter()
            .map(|v| (v.at, v.reference, v.approximation, v.relative_error))
            .collect(),
        derivation: r.derivation.clone(),
        pool: pool_py,
    })
}

// ---------------------------------------------------------------------------
// M5 — recurrence -> asymptotics (Poincaré–Perron)
// ---------------------------------------------------------------------------

/// Asymptotics of a P-recursive sequence, read off its recurrence.
///
/// Returned by :func:`alkahest.experimental.asymptotics_from_recurrence`.  The
/// object is arranged around one distinction, because it is the distinction a
/// research loop gets wrong:
///
/// * **Derived** — :attr:`growth_rate`, :attr:`polynomial_exponent`,
///   :meth:`roots`, :attr:`verdict`.  These are functions of the coefficient
///   polynomials and of nothing else: Poincaré–Perron applied to the
///   characteristic polynomial.  When the root is rational they are available
///   *exactly* as :attr:`growth_rate_exact` and
///   :attr:`polynomial_exponent_exact`.
/// * **Fitted** — :attr:`connection_constant`, and only that.  `C` in
///   ``u(n) ~ C·ρⁿ·n^α`` is determined by the initial conditions, not by the
///   recurrence, so it is extrapolated numerically from the exact terms.
///   :attr:`connection_constant_converged` says whether the extrapolation
///   agreed with a second one from a smaller range, and
///   :attr:`connection_constant_drift` says by how much.
///
/// :meth:`evidence` returns both halves as a dict for logging next to a result,
/// and :meth:`report` returns the family's usual
/// :class:`~alkahest.experimental.AsymptoticReport` with the hypotheses, the
/// numeric corroboration and the derivation log.
#[pyclass(name = "RecurrenceAsymptotics")]
struct PyRecurrenceAsymptotics {
    inner: CoreRecurrenceAsymptotics,
    growth_rate_exact_id: Option<ExprId>,
    polynomial_exponent_exact_id: Option<ExprId>,
    pool: Py<PyExprPool>,
}

#[pymethods]
impl PyRecurrenceAsymptotics {
    /// Recurrence order ``J``.
    #[getter]
    fn order(&self) -> usize {
        self.inner.characteristic.order
    }

    /// ``D`` — the largest degree among the coefficient polynomials.
    #[getter]
    fn coefficient_degree(&self) -> usize {
        self.inner.characteristic.coefficient_degree
    }

    /// ``"single_dominant_root"``, ``"equal_modulus_roots"``,
    /// ``"repeated_dominant_root"``, ``"degenerate_leading_coefficient"`` or
    /// ``"eventually_zero"``.
    ///
    /// Only the first gives a growth law.  The others are the hypotheses of
    /// Poincaré–Perron failing, reported rather than assumed away: equal-modulus
    /// roots make the solutions oscillate, and answering with one of them would
    /// be a wrong answer with a confident face on it.
    #[getter]
    fn verdict(&self) -> &'static str {
        self.inner.characteristic.verdict.tag()
    }

    /// One sentence saying what :attr:`verdict` means for the caller.
    #[getter]
    fn verdict_reason(&self) -> String {
        self.inner.characteristic.verdict.explanation()
    }

    /// ``ρ`` — the dominant characteristic root, or ``None``.
    ///
    /// **Derived.**  ``None`` exactly when :attr:`verdict` is not
    /// ``"single_dominant_root"``.
    #[getter]
    fn growth_rate(&self) -> Option<f64> {
        self.inner.characteristic.growth_rate
    }

    /// ``ρ`` as an exact rational :class:`~alkahest.Expr`, when it is one.
    ///
    /// ``None`` means "not a rational number, or not established" — Apéry's
    /// ``17 + 12√2`` is real and simple and has no entry here.
    #[getter]
    fn growth_rate_exact(&self, py: Python<'_>) -> Option<PyExpr> {
        self.growth_rate_exact_id.map(|id| PyExpr {
            id,
            pool: self.pool.clone_ref(py),
        })
    }

    /// ``α`` in ``u(n) ~ C·ρⁿ·n^α``, or ``None``.
    ///
    /// **Derived**, from ``α = −χ₁(ρ)/(ρ·χ'(ρ))``.  ``-0.5`` for the central
    /// binomial coefficients, ``-1.5`` for Catalan, Motzkin and Apéry.
    #[getter]
    fn polynomial_exponent(&self) -> Option<f64> {
        self.inner.characteristic.polynomial_exponent
    }

    /// ``α`` as an exact rational :class:`~alkahest.Expr`, when ``ρ`` is
    /// rational (then so is ``α``).
    #[getter]
    fn polynomial_exponent_exact(&self, py: Python<'_>) -> Option<PyExpr> {
        self.polynomial_exponent_exact_id.map(|id| PyExpr {
            id,
            pool: self.pool.clone_ref(py),
        })
    }

    /// ``C`` — **fitted**, never derived.  ``None`` when it was not fitted.
    ///
    /// Read :attr:`connection_constant_converged` before quoting it.  A value
    /// with ``converged`` ``False`` is evidence about the fit, not a result.
    #[getter]
    fn connection_constant(&self) -> Option<f64> {
        self.inner.connection.map(|c| c.value)
    }

    /// Whether the connection constant agreed with a second extrapolation from
    /// a smaller range of indices.
    #[getter]
    fn connection_constant_converged(&self) -> bool {
        self.inner.connection.is_some_and(|c| c.converged)
    }

    /// How far the two extrapolations of ``C`` differ, relative to their size.
    #[getter]
    fn connection_constant_drift(&self) -> Option<f64> {
        self.inner.connection.map(|c| c.relative_drift)
    }

    /// Largest index the connection constant was fitted at.
    #[getter]
    fn connection_constant_fitted_at(&self) -> Option<i64> {
        self.inner.connection.map(|c| c.fitted_at)
    }

    /// Whether the supplied terms were seen to follow the *dominant* root.
    ///
    /// ``None`` when no terms were supplied.  Poincaré's conclusion is that
    /// ``u(n+1)/u(n)`` tends to *some* characteristic root; ``False`` is the
    /// real answer that the sequence's dominant component vanishes, as it does
    /// for the constant solution of ``u(n+2) = 3u(n+1) − 2u(n)``.
    #[getter]
    fn follows_dominant_root(&self) -> Option<bool> {
        self.inner.follows_dominant_root
    }

    /// ``C·ρⁿ·n^α`` as an :class:`~alkahest.Expr`, or ``None``.
    ///
    /// Present only when the verdict gave a single law, the terms followed the
    /// dominant root, the constant converged and the result passed the numeric
    /// gate.  The constant inside it is fitted — see
    /// :attr:`connection_constant`.
    #[getter]
    fn leading_term(&self, py: Python<'_>) -> Option<PyExpr> {
        self.inner.leading_term.map(|id| PyExpr {
            id,
            pool: self.pool.clone_ref(py),
        })
    }

    /// Whether the enumeration of integer zeros of the leading coefficient was
    /// exhaustive.
    #[getter]
    fn singular_indices_complete(&self) -> bool {
        self.inner.characteristic.singular_indices_complete
    }

    /// Worst relative error observed by the numeric gate.
    #[getter]
    fn max_relative_error(&self) -> Option<f64> {
        self.inner.max_relative_error()
    }

    /// Every root of the characteristic polynomial, modulus-descending.
    ///
    /// ``[(re, im, modulus, multiplicity)]``.  The multiplicity is **exact** —
    /// it comes from the squarefree decomposition of ``χ`` over ``ℚ``, not from
    /// clustering the numeric roots.
    fn roots(&self) -> Vec<(f64, f64, f64, usize)> {
        self.inner
            .characteristic
            .roots
            .iter()
            .map(|r| (r.re, r.im, r.modulus, r.multiplicity))
            .collect()
    }

    /// Integer ``n ≥ start`` at which the leading coefficient vanishes.
    ///
    /// Poincaré–Perron needs it non-zero for large ``n``; since it is a
    /// polynomial there are finitely many exceptions and the theorem applies
    /// beyond the largest.  See :attr:`singular_indices_complete`.
    fn singular_indices(&self) -> Vec<i64> {
        self.inner.characteristic.singular_indices.clone()
    }

    /// The derived and the fitted halves, as a dict, for logging next to a
    /// result.
    ///
    /// Sibling of :meth:`alkahest.GuessedRecurrence.evidence`.  ``derived``
    /// holds what follows from the recurrence, ``fitted`` holds the connection
    /// constant and how well it converged; a loop that records this cannot
    /// later mistake one for the other.
    fn evidence(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let out = PyDict::new(py);

        let derived = PyDict::new(py);
        derived.set_item("order", self.inner.characteristic.order)?;
        derived.set_item("verdict", self.inner.characteristic.verdict.tag())?;
        derived.set_item("growth_rate", self.inner.characteristic.growth_rate)?;
        derived.set_item(
            "polynomial_exponent",
            self.inner.characteristic.polynomial_exponent,
        )?;
        derived.set_item("roots", self.roots())?;
        derived.set_item("singular_indices", self.singular_indices())?;
        out.set_item("derived", derived)?;

        let fitted = PyDict::new(py);
        fitted.set_item("connection_constant", self.connection_constant())?;
        fitted.set_item("converged", self.connection_constant_converged())?;
        fitted.set_item("relative_drift", self.connection_constant_drift())?;
        fitted.set_item("fitted_at", self.connection_constant_fitted_at())?;
        fitted.set_item(
            "refit_at",
            self.inner
                .connection
                .map(|c: CoreConnectionConstant| c.refit_at),
        )?;
        out.set_item("fitted", fitted)?;

        out.set_item("follows_dominant_root", self.inner.follows_dominant_root)?;
        out.set_item("max_relative_error", self.max_relative_error())?;
        Ok(out.unbind())
    }

    /// The result as the asymptotics family's usual
    /// :class:`~alkahest.experimental.AsymptoticReport`.
    ///
    /// This is where the hypotheses, the numeric corroboration and the
    /// derivation log live, so there is exactly one place to read them from.
    /// ``terms`` is empty when :attr:`leading_term` is ``None``; ``rigor`` is
    /// always ``"numerically_consistent"``, because the modulus separation is
    /// decided numerically and the constant is fitted.
    fn report(&self, py: Python<'_>) -> PyAsymptoticReport {
        let r = self.inner.report();
        PyAsymptoticReport {
            method: r.method.to_string(),
            term_ids: r.terms.clone(),
            rigor: r.rigor.tag().to_string(),
            hypotheses: r
                .hypotheses
                .iter()
                .map(|h| (h.status.tag().to_string(), h.statement.clone()))
                .collect(),
            verification: r
                .verification
                .iter()
                .map(|v| (v.at, v.reference, v.approximation, v.relative_error))
                .collect(),
            derivation: r.derivation.clone(),
            pool: self.pool.clone_ref(py),
        }
    }

    fn __repr__(&self) -> String {
        let verdict = self.inner.characteristic.verdict.tag();
        match self.inner.characteristic.growth_rate {
            Some(rho) => format!(
                "RecurrenceAsymptotics(verdict={verdict:?}, growth_rate={rho}, \
                 polynomial_exponent={}, connection_constant={} [fitted])",
                self.inner
                    .characteristic
                    .polynomial_exponent
                    .map_or_else(|| "None".to_string(), |a| a.to_string()),
                self.connection_constant()
                    .map_or_else(|| "None".to_string(), |c| c.to_string()),
            ),
            None => format!("RecurrenceAsymptotics(verdict={verdict:?}, no growth law)"),
        }
    }
}

/// One recurrence coefficient: an `Expr` in `n`, or ascending integer
/// coefficients of a polynomial in `n`.
///
/// The second form exists for `GuessedRecurrence.coeffs`, whose entries are
/// arbitrary-size Python ints. Routing them through `big_integer_from_py` keeps
/// them exact; building the same polynomial with Python arithmetic
/// (`c * n**j`) silently turns anything past 2⁵³ into a float, which for a
/// recurrence fitted to `(2n)!`-scale terms is most of them.
fn coerce_recurrence_coefficient(
    py: Python<'_>,
    pool_py: &Py<PyExprPool>,
    n: ExprId,
    v: &Bound<'_, PyAny>,
    which: usize,
) -> PyResult<ExprId> {
    if let Ok(e) = v.extract::<PyRef<PyExpr>>() {
        if !e.pool.is(pool_py) {
            return Err(pool_mismatch_err());
        }
        return Ok(e.id);
    }
    let bad_shape = || {
        PyTypeError::new_err(format!(
            "coeffs[{which}] must be an alkahest Expr or a sequence of integers \
             (ascending coefficients of a polynomial in n), got {}",
            v.get_type()
        ))
    };
    // A `str` iterates as characters, so `extract::<Vec<_>>()` would accept one
    // and then fail deep inside the integer parse with a message about the
    // wrong thing.
    if v.is_instance_of::<pyo3::types::PyString>() || v.is_instance_of::<pyo3::types::PyBytes>() {
        return Err(bad_shape());
    }
    let items: Vec<Bound<'_, PyAny>> = v.extract().map_err(|_| bad_shape())?;
    let pool = pool_py.borrow(py);
    let mut terms: Vec<ExprId> = Vec::new();
    for (j, item) in items.iter().enumerate() {
        if item.is_instance_of::<pyo3::types::PyFloat>() {
            return Err(PyTypeError::new_err(format!(
                "coeffs[{which}][{j}] is a float; a recurrence coefficient must be an exact \
                 integer — the characteristic polynomial is computed in exact arithmetic and \
                 a rounded coefficient describes a different recurrence"
            )));
        }
        let c = big_integer_from_py(item)?;
        if c == 0 {
            continue;
        }
        let lit = pool.inner.integer(c);
        terms.push(if j == 0 {
            lit
        } else {
            let power = pool.inner.pow(n, pool.inner.integer(j as i64));
            pool.inner.mul(vec![lit, power])
        });
    }
    Ok(if terms.is_empty() {
        pool.inner.integer(0_i32)
    } else {
        core_simplify(pool.inner.add(terms), &pool.inner).value
    })
}

/// One sequence term: a Python int, or a `(numerator, denominator)` pair.
///
/// A `float` is refused rather than converted, for the reason
/// `guess_holonomic` refuses one: `0.1` is not one tenth, and the arithmetic
/// downstream of here is exact and would happily fit a growth law to a
/// different sequence.
fn coerce_sequence_term(v: &Bound<'_, PyAny>, which: usize) -> PyResult<rug::Rational> {
    if v.is_instance_of::<pyo3::types::PyFloat>() {
        return Err(PyTypeError::new_err(format!(
            "terms[{which}] is a float; sequence terms must be exact (an int, or a \
             (numerator, denominator) pair) — a growth law fitted to rounded terms is a \
             growth law for a different sequence"
        )));
    }
    if let Ok((num, den)) = v.extract::<(Bound<'_, PyAny>, Bound<'_, PyAny>)>() {
        let (num, den) = (big_integer_from_py(&num)?, big_integer_from_py(&den)?);
        if den == 0 {
            return Err(pyo3::exceptions::PyZeroDivisionError::new_err(format!(
                "terms[{which}] has a zero denominator"
            )));
        }
        return Ok(rug::Rational::from((num, den)));
    }
    Ok(rug::Rational::from(big_integer_from_py(v)?))
}

/// `alkahest.experimental.asymptotics_from_recurrence(coeffs, n, *, terms=None, start=0)`
///
/// Growth of the sequence satisfying ``Σ_i coeffs[i](n)·u(n+i) = 0``, by
/// Poincaré–Perron.  ``coeffs`` are the coefficient polynomials ``p_0 … p_J``,
/// each an ``Expr`` in ``n`` or a sequence of ascending integer coefficients;
/// ``terms`` are the exact leading terms with ``terms[0] = u(start)``.
///
/// The growth rate ``ρ`` and the polynomial exponent ``α`` are **derived** from
/// the recurrence.  The connection constant ``C`` in ``u(n) ~ C·ρⁿ·n^α`` is
/// **not** — it depends on the initial conditions — so it is extrapolated
/// numerically from the terms and reported separately, the way
/// :func:`~alkahest.experimental.euler_maclaurin` reports its additive
/// constant.  Pass no terms and you still get ``ρ``, ``α`` and the roots.
///
/// A degenerate case is *reported*, not refused and not papered over:
/// equal-modulus roots, a repeated dominant root, a leading coefficient whose
/// top-degree part vanishes, or an eventually-zero sequence each set
/// :attr:`~alkahest.experimental.RecurrenceAsymptotics.verdict` and leave
/// ``growth_rate`` as ``None``.
///
/// Raises :exc:`alkahest.AsymptoticError` only for malformed input: fewer than
/// two coefficients, a coefficient that is not a polynomial in ``n`` over
/// ``ℚ``, or a characteristic polynomial all of whose roots are zero.
#[pyfunction]
#[pyo3(
    name = "asymptotics_from_recurrence",
    signature = (coeffs, n, *, terms = None, start = 0)
)]
fn py_asymptotics_from_recurrence(
    py: Python<'_>,
    coeffs: Vec<Bound<'_, PyAny>>,
    n: PyRef<PyExpr>,
    terms: Option<Vec<Bound<'_, PyAny>>>,
    start: i64,
) -> PyResult<PyRecurrenceAsymptotics> {
    let pool_py = n.pool.clone_ref(py);
    let mut coeff_ids = Vec::with_capacity(coeffs.len());
    for (i, c) in coeffs.iter().enumerate() {
        coeff_ids.push(coerce_recurrence_coefficient(py, &pool_py, n.id, c, i)?);
    }
    {
        let pool = pool_py.borrow(py);
        guard_depth(&pool.inner, n.id)?;
        guard_depth_all(&pool.inner, &coeff_ids)?;
    }
    let mut exact_terms = Vec::new();
    for (i, t) in terms.unwrap_or_default().iter().enumerate() {
        exact_terms.push(coerce_sequence_term(t, i)?);
    }

    let (inner, growth_rate_exact_id, polynomial_exponent_exact_id) = {
        let pool = pool_py.borrow(py);
        let inner =
            core_asymptotics_from_recurrence(&coeff_ids, n.id, &exact_terms, start, &pool.inner)
                .map_err(asymptotic_error_to_py)?;
        let rho = inner
            .characteristic
            .growth_rate_exact
            .as_ref()
            .map(|q| pool.inner.rational(q.numer().clone(), q.denom().clone()));
        let alpha = inner
            .characteristic
            .polynomial_exponent_exact
            .as_ref()
            .map(|q| pool.inner.rational(q.numer().clone(), q.denom().clone()));
        (inner, rho, alpha)
    };
    Ok(PyRecurrenceAsymptotics {
        inner,
        growth_rate_exact_id,
        polynomial_exponent_exact_id,
        pool: pool_py,
    })
}

/// `alkahest.match_pattern(pattern_expr, expr) -> list[dict[str, Expr]]`
///
/// Find all AC-aware matches of `pattern_expr` anywhere in `expr`.
/// Each match is returned as a dict mapping wildcard names to matched
/// sub-expressions.  Wildcards are symbols whose names start with a
/// lower-case letter.  Set `wildcards=False` to treat every symbol as a literal
/// (e.g. when the pattern is a single variable like `x`).
#[pyfunction]
#[pyo3(signature = (pattern_expr, expr, *, wildcards = true))]
fn match_pattern(
    py: Python<'_>,
    pattern_expr: PyRef<PyExpr>,
    expr: PyRef<PyExpr>,
    wildcards: bool,
) -> PyResult<Py<PyAny>> {
    same_pool!("match_pattern"; pattern_expr, expr);
    let pool_py = pattern_expr.pool.clone_ref(py);
    let matches = {
        let pool = pool_py.borrow(py);
        // The matcher recurses over both sides, so both need the guard.
        alkahest_core::check_expr_depths(&pool.inner, &[pattern_expr.id, expr.id])
            .map_err(depth_error_to_py)?;
        let pat = Pattern::from_expr(pattern_expr.id);
        core_match_pattern_with_config(&pat, expr.id, &pool.inner, MatchConfig { wildcards })
    };
    let out = PyList::empty(py);
    for subst in matches {
        let d = PyDict::new(py);
        for (name, id) in subst.bindings {
            let expr_py = PyExpr {
                id,
                pool: pool_py.clone_ref(py),
            };
            d.set_item(name, expr_py.into_py_any(py)?)?;
        }
        out.append(d)?;
    }
    out.into_py_any(py)
}

// ---------------------------------------------------------------------------
// PyRewriteRule — wrapper for user-defined pattern rules (R-5)
// ---------------------------------------------------------------------------

#[pyclass(name = "RewriteRule")]
struct PyRewriteRule {
    inner: PatternRule,
    /// The pool `inner`'s ids index: a rule only applies to expressions from
    /// the same pool (`simplify_with` refuses others, `E-POOL-001`).
    pool: Py<PyExprPool>,
}

impl PoolBound for PyRewriteRule {
    fn for_each_pool(&self, f: &mut dyn FnMut(*mut pyo3::ffi::PyObject)) {
        self.pool.for_each_pool(f)
    }
}

/// `alkahest.make_rule(lhs, rhs, sequence=None)` — create a rewrite rule from
/// two expressions.
///
/// Symbols whose names start with a lower-case letter in `lhs` are wildcards
/// that bind to any sub-expression; the same names in `rhs` are replaced by
/// the bound values.
///
/// ``sequence`` lists noncommutative symbols of ``lhs`` that are *sequence
/// wildcards*: in ``make_rule(A*X*B, ..., sequence=[X])`` the symbol ``X``
/// matches any contiguous run of noncommutative factors between ``A`` and
/// ``B`` (possibly empty), and ``X`` in ``rhs`` is replaced by that run.
/// Matching is leftmost, and each sequence wildcard takes the shortest run
/// that lets the rest match. A sequence rule only fires inside a product of
/// at least two noncommutative factors, and applies through ``simplify_with``
/// (not ``nc_rewrite``). Raises ``NcError`` ``E-NC-009`` for a malformed
/// pattern.
///
/// Example::
///
///     rule = alkahest.make_rule(a*b + a*c, a*(b + c))  # factoring rule
///     result = alkahest.simplify_with(expr, [rule])
#[pyfunction]
#[pyo3(signature = (lhs, rhs, sequence = None))]
fn make_rule(
    py: Python<'_>,
    lhs: PyRef<PyExpr>,
    rhs: PyRef<PyExpr>,
    sequence: Option<Vec<PyRef<PyExpr>>>,
) -> PyResult<PyRewriteRule> {
    same_pool!("make_rule"; lhs, rhs);
    let mut inner = PatternRule::new(Pattern::from_expr(lhs.id), rhs.id);
    if let Some(vars) = sequence {
        same_pool!("make_rule"; lhs, vars);
        let ids: Vec<ExprId> = vars.iter().map(|v| v.id).collect();
        let pool = lhs.pool.borrow(py);
        inner = inner
            .with_sequence_wildcards(ids, &pool.inner)
            .map_err(noncommutative::nc_err)?;
    }
    Ok(PyRewriteRule {
        inner,
        pool: lhs.pool.clone_ref(py),
    })
}

/// `alkahest.simplify_with(expr, rules)` — simplify using a custom rule list.
///
/// `rules` is a list of `RewriteRule` objects (e.g. from `make_rule`).
/// The default arithmetic rules are NOT included; combine with
/// `alkahest.default_rules()` if needed.
#[pyfunction]
#[pyo3(name = "simplify_with")]
fn py_simplify_with(
    py: Python<'_>,
    expr: PyRef<PyExpr>,
    rules: Vec<PyRef<PyRewriteRule>>,
) -> PyResult<PyDerivedResult> {
    same_pool!("simplify_with"; expr, rules);
    // We can't easily collect into `Vec<Box<dyn RewriteRule>>` due to trait
    // object lifetime constraints from PyO3, so we re-implement the engine loop.
    // Build a list of lhs/rhs pairs and apply PatternRule inline.
    let pool_py = expr.pool.clone_ref(py);
    let rule_list: Vec<PatternRule> = rules.iter().map(|r| r.inner.clone()).collect();

    let derived = {
        let pool = pool_py.borrow(py);
        // This ran unguarded, which was safe only as long as the traversal was
        // the whole story. It is not: the pass ends in the colored e-graph
        // when the expression carries static domain facts, and that recursion
        // segfaults on a deep enough input.
        guard_simplify_depth(&pool.inner, expr.id)?;
        // GIL released for the core call; see `py_integrate`. The rule boxes
        // are built inside the closure: only the `(lhs, rhs)` ids cross.
        let (id, pool) = (expr.id, &pool.inner);
        py.detach(move || {
            let boxed: Vec<Box<dyn RewriteRule>> = rule_list
                .into_iter()
                .map(|r| Box::new(r) as Box<dyn RewriteRule>)
                .collect();
            // Non-commutative input: re-expand and re-apply until the rules
            // stop firing, so `X*P -> P*X + i*hbar` reaches inside `X*P*P`.
            alkahest_core::algebra::nc_poly::simplify_with_noncommutative(
                id,
                pool,
                &boxed,
                SimplifyConfig::default(),
            )
        })
    };
    Ok(make_derived_result(py, derived, pool_py, None))
}

/// `alkahest.simplify_expanded(expr)` — simplify with distributive expansion.
///
/// Applies `(a + b) * c → a*c + b*c` in addition to all default rules.
#[pyfunction]
#[pyo3(name = "simplify_expanded")]
fn py_simplify_expanded(py: Python<'_>, expr: PyRef<PyExpr>) -> PyResult<PyDerivedResult> {
    let derived = {
        let pool = expr.pool.borrow(py);
        guard_simplify_depth(&pool.inner, expr.id)?;
        let (id, pool) = (expr.id, &pool.inner);
        py.detach(|| alkahest_core::simplify_expanded(id, pool))
    };
    let pool_py = expr.pool.clone_ref(py);
    Ok(make_derived_result(py, derived, pool_py, None))
}

/// `alkahest.simplify_trig(expr)` — simplify with trigonometric identities.
#[pyfunction]
#[pyo3(name = "simplify_trig")]
fn py_simplify_trig(py: Python<'_>, expr: PyRef<PyExpr>) -> PyResult<PyDerivedResult> {
    let derived = {
        let pool = expr.pool.borrow(py);
        guard_simplify_depth(&pool.inner, expr.id)?;
        let (id, pool) = (expr.id, &pool.inner);
        py.detach(|| alkahest_core::simplify_trig(id, pool))
    };
    let pool_py = expr.pool.clone_ref(py);
    Ok(make_derived_result(py, derived, pool_py, None))
}

/// `alkahest.simplify_trig_normal_form(expr)` — reduce to a trig normal form.
///
/// Runs the full algebraic core *with bounded polynomial expansion* plus the
/// sin/cos-polynomial trig identities — argument-sign normalization and the
/// Pythagorean identity, including its multi-angle case — driven to a fixed
/// point. Unlike :func:`simplify_trig` (trig identities only, no expansion),
/// this composes product expansion, constant folding, like-term collection,
/// and Pythagorean reduction into a single call.
///
/// The headline use case is verifying orthogonality of a rotation
/// (direction-cosine) matrix: every entry of ``R.T @ R - I`` collapses to ``0``.
/// It reduces in the sin/cos monomial basis and does not introduce
/// compound-angle (``sin(2u)``, ``sin(u+v)``, …) forms. This bundle is heavier
/// than :func:`simplify` and is opt-in.
#[pyfunction]
#[pyo3(name = "simplify_trig_normal_form")]
fn py_simplify_trig_normal_form(py: Python<'_>, expr: PyRef<PyExpr>) -> PyResult<PyDerivedResult> {
    let derived = {
        let pool = expr.pool.borrow(py);
        guard_simplify_depth(&pool.inner, expr.id)?;
        let (id, pool) = (expr.id, &pool.inner);
        py.detach(|| core_simplify_trig_normal_form(id, pool))
    };
    let pool_py = expr.pool.clone_ref(py);
    Ok(make_derived_result(py, derived, pool_py, None))
}

/// `alkahest.simplify_log_exp(expr, assumptions=None)` — simplify with log/exp identities.
///
/// Unconditional rules: `log(exp(x))→x`, `exp(x)·exp(y)→exp(x+y)`.
/// Branch-cut identities (`exp(log(x))→x`, sum/power/quotient of logs) require
/// positivity facts from ``assumptions`` or ``Domain.Positive`` symbols.
#[pyfunction]
#[pyo3(name = "simplify_log_exp", signature = (expr, assumptions=None))]
fn py_simplify_log_exp(
    py: Python<'_>,
    expr: PyRef<PyExpr>,
    assumptions: Option<PyRef<PyAssumptions>>,
) -> PyResult<PyDerivedResult> {
    if let Some(ref a) = assumptions {
        if !a.pool.is(&expr.pool) {
            return Err(pool_mismatch_err());
        }
    }
    let derived = {
        let pool = expr.pool.borrow(py);
        guard_depth(&pool.inner, expr.id)?;
        let facts = match &assumptions {
            Some(a) => a.inner.facts().to_vec(),
            None => Vec::new(),
        };
        let (id, pool) = (expr.id, &pool.inner);
        py.detach(|| core_simplify_log_exp(id, pool, &facts))
    };
    let pool_py = expr.pool.clone_ref(py);
    Ok(make_derived_result(py, derived, pool_py, None))
}

/// `alkahest._zero_test(expr, assumptions=None)` — the G4 zero decision
/// procedure.  Returns `(verdict, status, method, evidence)`; the Python
/// wrappers `is_zero` / `equals` build on it.
#[pyfunction]
#[pyo3(name = "_zero_test", signature = (expr, assumptions=None))]
fn py_zero_test(
    py: Python<'_>,
    expr: PyRef<PyExpr>,
    assumptions: Option<PyRef<PyAssumptions>>,
) -> PyResult<(Option<bool>, &'static str, &'static str, Vec<String>)> {
    if let Some(ref a) = assumptions {
        if !a.pool.is(&expr.pool) {
            return Err(pool_mismatch_err());
        }
    }
    let pool = expr.pool.borrow(py);
    guard_depth(&pool.inner, expr.id)?;
    let ctx = assumptions.as_ref().map(|a| &a.inner);
    let (id, pool) = (expr.id, &pool.inner);
    let t = py.detach(|| alkahest_core::zero_test(id, pool, ctx));
    Ok((t.verdict(), t.status.as_str(), t.method, t.evidence))
}

/// `alkahest.to_real_form(expr, assumptions=None) -> Expr`
///
/// Rewrite ``expr`` into an equal expression with no imaginary unit and no
/// square root of a negative quantity: ``exp(±i·θ)`` pairs become
/// ``cos``/``sin``, ``exp(a ± √(−b))`` with ``b > 0`` becomes
/// ``e^a·(cos √b ± i sin √b)``, ``cosh(i·x)`` becomes ``cos x``, and perfect
/// squares leave square roots (``√(c²·k)`` → ``|c|·√k``, → ``c·√k`` once
/// ``c ≥ 0`` is known). The real part is returned only when the imaginary
/// part is *proved* identically zero; otherwise ``expr`` comes back
/// unchanged. Free symbols must be real (any domain but ``Complex``).
///
/// Args:
///     expr: the expression to rewrite.
///     assumptions: optional :class:`Assumptions` (``k > 0``, ``a >= 0``…);
///         the active ``alkahest.context(assumptions=...)`` and symbol
///         domains always apply.
///
/// Returns:
///     Expr: an equal expression, real-valued where it could be proved so.
///
/// Example:
///     >>> p = ExprPool(); a = p.symbol("a")
///     >>> to_real_form(sqrt(4*a**2))
///     (2 * abs(a))
#[pyfunction]
#[pyo3(name = "to_real_form", signature = (expr, assumptions=None))]
fn py_to_real_form(
    py: Python<'_>,
    expr: PyRef<PyExpr>,
    assumptions: Option<PyRef<PyAssumptions>>,
) -> PyResult<PyExpr> {
    if let Some(ref a) = assumptions {
        if !a.pool.is(&expr.pool) {
            return Err(pool_mismatch_err());
        }
    }
    let pool_py = expr.pool.clone_ref(py);
    let id = {
        let pool = pool_py.borrow(py);
        guard_depth(&pool.inner, expr.id)?;
        let empty = alkahest_core::simplify::AssumptionContext::new();
        let ctx = assumptions.as_ref().map(|a| &a.inner).unwrap_or(&empty);
        let (id, pool) = (expr.id, &pool.inner);
        py.detach(|| alkahest_core::simplify::to_real_form(id, pool, ctx))
    };
    Ok(PyExpr { id, pool: pool_py })
}

/// Private: the cheap gate in front of an unconditional `to_real_form` (see
/// `simplify::real_form::may_need_real_form`). `False` for an expression that
/// has no imaginary unit and no root of anything but a positive numeric
/// constant (`5*sqrt(2)/2`), which is already real.
#[pyfunction]
#[pyo3(name = "_may_need_real_form")]
fn py_may_need_real_form(py: Python<'_>, expr: PyRef<PyExpr>) -> bool {
    alkahest_core::simplify::real_form::may_need_real_form(expr.id, &expr.pool.borrow(py).inner)
}

/// `alkahest.rewrite_piecewise(expr) -> Expr`
///
/// Lower ``abs``, ``sign``, ``heaviside``, ``min`` and ``max`` to
/// :func:`piecewise`, everywhere in ``expr``.
///
/// ``abs(g)`` becomes ``Piecewise((g >= 0, g); -g)``; ``min(a, b)`` becomes
/// ``Piecewise((a <= b, a); b)`` and ``max(a, b)`` the ``>=`` form (more than
/// two arguments fold to the right); ``sign`` and ``heaviside`` use their
/// registry values at 0 (``0`` and ``1/2``).  The lowered form agrees with the
/// original at every point.  ``floor``/``ceil``/``round`` have infinitely many
/// pieces and are left alone.  :func:`integrate` applies this itself.
///
/// Example:
///     >>> p = ExprPool(); x = p.symbol("x")
///     >>> rewrite_piecewise(abs(x))
///     Piecewise((x >= 0, x); -x)
#[pyfunction]
#[pyo3(name = "rewrite_piecewise")]
fn py_rewrite_piecewise(py: Python<'_>, expr: PyRef<PyExpr>) -> PyResult<PyExpr> {
    let pool_py = expr.pool.clone_ref(py);
    let id = {
        let pool = pool_py.borrow(py);
        guard_depth(&pool.inner, expr.id)?;
        let (id, pool) = (expr.id, &pool.inner);
        py.detach(|| alkahest_core::simplify::rewrite_piecewise(id, pool))
    };
    Ok(PyExpr { id, pool: pool_py })
}

// ---------------------------------------------------------------------------
// V5-1 — Lean 4 certificate exporter
// ---------------------------------------------------------------------------

/// `alkahest.to_lean(expr_or_result) -> str`
///
/// Generate a Lean 4 proof certificate from a derivation.
///
/// Accepts:
///
/// - An :class:`Expr` — the default simplifier runs first, then the
///   derivation log is certified.  Equivalent to
///   ``to_lean(simplify(expr))``.
/// - A :class:`DerivedResult` returned by any operation — exactly its
///   :attr:`~DerivedResult.certificate`: a rewrite log as one ``example`` per
///   step, an integral via the FTC derivative relation, a limit via
///   ``Filter.Tendsto``, a Gosper sum via a ``Finset`` telescope, a resultant
///   as its Sylvester determinant (up to 7×7), the derivative of a
///   ``Piecewise`` branch by branch on each branch's open region.
/// - Any object with its own ``to_lean()`` method (e.g. a
///   :class:`PositivityCertificate`, or a :class:`ZeilbergerCertificate`,
///   whose certificate is the telescoping identity).
///
/// Every free variable of the statement is universally bound by an explicit
/// ``(x : ℝ)`` binder, and the statement is the computed result itself — never
/// an algorithm's input restated as equal to its output.
///
/// Returns a string containing the complete ``.lean`` source file. It never
/// returns an empty string: when no sound certificate exists (the shape is
/// outside the certifiable fragment, nothing was derived, or the object has
/// no Lean encoding at all), it raises
/// :class:`CertificateUnavailableError` (``E-CERT-001``).
///
/// Example::
///
///     result = alkahest.simplify_trig(sin(x)**2 + cos(x)**2)
///     print(alkahest.to_lean(result))  # certifies via trig identities
#[pyfunction]
#[pyo3(name = "to_lean")]
fn py_to_lean(py: Python<'_>, arg: &Bound<'_, PyAny>) -> PyResult<String> {
    if let Ok(derived_bound) = arg.cast::<PyDerivedResult>() {
        let d = derived_bound.borrow();
        // `expr_to_lean` recurses once per level with no cap.
        guard_expr_depth(py, &d.value)?;
        if let Some(src) = d.certificate(py) {
            return Ok(src);
        }
        let status = d.certificate_status(py);
        let reason: String = status
            .get_item("reason")
            .ok()
            .flatten()
            .and_then(|r| r.extract().ok())
            .unwrap_or_else(|| "withheld".to_string());
        let mut blocking: Vec<String> = Vec::new();
        if let Ok(Some(steps)) = status.get_item("blocking_steps") {
            if let Ok(list) = steps.cast::<PyList>() {
                for step in list.iter() {
                    if let Ok(Some(rule)) = step
                        .cast::<PyDict>()
                        .map(|s| s.get_item("rule").ok().flatten())
                    {
                        if let Ok(rule) = rule.extract::<String>() {
                            if !blocking.contains(&rule) {
                                blocking.push(rule);
                            }
                        }
                    }
                }
            }
        }
        let remediation = if !blocking.is_empty() {
            format!(
                "No sound Lean statement exists for rewrite rule(s) {}. Use \
                 alkahest.certificate_coverage() to find a certifiable route.",
                blocking.join(", ")
            )
        } else if reason == "withheld_no_derivation" {
            "The derivation log is empty — the operation changed nothing, so there is \
             no theorem to certify."
                .to_string()
        } else {
            "This shape is outside the certifiable fragment. Use \
             alkahest.certificate_coverage() to see which shapes certify."
                .to_string()
        };
        return Err(certificate_unavailable(
            py,
            &format!("no Lean certificate available for this result ({reason})"),
            &remediation,
        ));
    }
    if let Ok(expr_bound) = arg.cast::<PyExpr>() {
        let expr = expr_bound.borrow();
        let pool_py = expr.pool.clone_ref(py);
        let derived = {
            let pool = pool_py.borrow(py);
            guard_depth(&pool.inner, expr.id)?;
            core_simplify(expr.id, &pool.inner)
        };
        // Part C: the default simplifier may leave the expression untouched
        // (e.g. `exp(log(x))`, whose rewrite lives in `simplify_log_exp`, not
        // the default set). Emitting `example : e = e := rfl` in that case reads
        // as a proven theorem about `e` when nothing was actually derived.
        if derived.log.is_empty() {
            return Err(certificate_unavailable(
                py,
                "no Lean certificate available for this expression (withheld_no_derivation)",
                "The default simplifier leaves this expression unchanged, so there is no \
                 theorem to certify. Run a specific simplifier (simplify_trig, \
                 simplify_log_exp, …) and pass its DerivedResult.",
            ));
        }
        let pool = pool_py.borrow(py);
        let src = alkahest_core::emit_lean(&derived, &pool.inner);
        if src.is_empty() || src.contains("sorry") || src.contains("admit") {
            return Err(certificate_unavailable(
                py,
                "no Lean certificate available for this expression (withheld_uncertifiable_step)",
                "A rewrite in the simplification has no sound Lean statement. Use \
                 alkahest.certificate_coverage() to see which shapes certify.",
            ));
        }
        return Ok(src);
    }
    // Objects that render themselves (`PositivityCertificate.to_lean()`).
    let type_name: String = arg
        .get_type()
        .getattr("__name__")
        .and_then(|n| n.extract())
        .unwrap_or_else(|_| "object".to_string());
    if let Ok(method) = arg.getattr("to_lean") {
        if method.is_callable() {
            let out = method.call0()?;
            if let Ok(Some(src)) = out.extract::<Option<String>>() {
                if !src.is_empty() && !src.contains("sorry") && !src.contains("admit") {
                    return Ok(src);
                }
            }
            return Err(certificate_unavailable(
                py,
                &format!("no Lean certificate available for this {type_name}"),
                "Its own to_lean() withheld the statement: it cannot be emitted soundly.",
            ));
        }
    }
    // An Alkahest result type with no Lean encoding is a coded refusal, not a
    // TypeError: the call is well-formed, the certificate does not exist.
    // Native classes report `__module__ == "builtins"`, so identify them by
    // the public `alkahest.<Name>` binding instead.
    let module: String = arg
        .get_type()
        .getattr("__module__")
        .and_then(|m| m.extract())
        .unwrap_or_default();
    let exported = py
        .import("alkahest")
        .and_then(|m| m.getattr(type_name.as_str()))
        .map(|t| t.is(arg.get_type()))
        .unwrap_or(false);
    if exported || module == "alkahest" || module.starts_with("alkahest.") {
        return Err(certificate_unavailable(
            py,
            &format!(
                "no Lean certificate available for a {type_name}: to_lean has no emitter for it"
            ),
            "to_lean certifies Expr / DerivedResult derivations (rewrites, derivatives, \
             integrals, limits, Gosper sums, resultants) and objects with their own \
             to_lean(). Verify this result with its own checks (e.g. .verify()).",
        ));
    }
    Err(PyTypeError::new_err(format!(
        "to_lean() expects an Expr or DerivedResult, got {type_name}"
    )))
}

/// `CertificateUnavailableError` (`E-CERT-001`) — the Python-only exception
/// the certificate ledger raises — built from Rust.
fn certificate_unavailable(py: Python<'_>, message: &str, remediation: &str) -> PyErr {
    let build = || -> PyResult<PyErr> {
        let cls = py
            .import("alkahest.exceptions")?
            .getattr("CertificateUnavailableError")?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("remediation", remediation)?;
        let exc = cls.call((format!("[E-CERT-001] {message}"),), Some(&kwargs))?;
        Ok(PyErr::from_value(exc))
    };
    build().unwrap_or_else(|e| e)
}

// ---------------------------------------------------------------------------
// P2-3 — SMT-LIB 2 exporter (the export half of the SMT/SAT bridge)
// ---------------------------------------------------------------------------

fn smtlib_error_to_py(e: alkahest_core::logic::smtlib::SmtLibError) -> PyErr {
    Python::attach(|py| {
        // Deliberately *not* a dedicated PyO3 exception class: `SmtError` is a
        // pure-Python class in `alkahest/exceptions.py` and is not in
        // `_NATIVE_EXCEPTION_OVERLAY`, so a native `PySmtError` would be a
        // *different* class from the `ak.SmtError` callers write `except` for.
        // `alkahest/smt.py` re-raises this as `SmtError`, preserving `.code`.
        let exc_type = py.get_type::<PyAlkahestError>();
        make_structured_err(py, &exc_type, &e)
    })
}

/// `alkahest.to_smtlib(formula, logic="auto", *, check_sat=True, get_model=True) -> str`
///
/// Export a predicate (or quantified) :class:`Expr` as a complete, runnable
/// SMT-LIB 2 script — the SMT counterpart of :func:`alkahest.to_lean`.
///
/// ``logic`` is ``"auto"`` (infer the weakest logic that fits) or one of
/// ``QF_LIA``, ``QF_NIA``, ``QF_LRA``, ``QF_NRA``, ``QF_LIRA``, ``QF_NIRA``,
/// their quantified counterparts, or ``ALL``.  A named logic that is too weak
/// for the formula is an error rather than a downgrade.
///
/// Raises with the stable code ``E-SMT-002`` when the formula is outside the
/// exportable fragment; :func:`alkahest.smt.supported` is the plan-ahead
/// predicate that answers the same question without raising.
///
/// Example::
///
///     f = alkahest.And(pool.gt(x * x, pool.integer(2)), pool.lt(x, pool.integer(0)))
///     print(alkahest.to_smtlib(f))
#[pyfunction]
#[pyo3(
    name = "to_smtlib",
    signature = (formula, logic = "auto", *, check_sat = true, get_model = true)
)]
fn py_to_smtlib(
    py: Python<'_>,
    formula: PyRef<PyExpr>,
    logic: &str,
    check_sat: bool,
    get_model: bool,
) -> PyResult<String> {
    let pool = formula.pool.borrow(py);
    guard_depth(&pool.inner, formula.id)?;
    let opts = alkahest_core::logic::smtlib::SmtLibOptions {
        logic: if logic == "auto" { None } else { Some(logic) },
        check_sat,
        get_model,
    };
    alkahest_core::logic::smtlib::to_smtlib(formula.id, &pool.inner, &opts)
        .map_err(smtlib_error_to_py)
}

// ---------------------------------------------------------------------------
// subs — substitution primitive (R-6)
// ---------------------------------------------------------------------------

/// `alkahest.subs(expr, mapping)` — replace sub-expressions.
///
/// `mapping` is a dict mapping `Expr` → `Expr`.  Every sub-expression of
/// `expr` that appears as a key is replaced by the corresponding value.
///
/// Example::
///
///     result = alkahest.subs(expr, {x: pool.integer(3)})
#[pyfunction]
#[pyo3(name = "subs")]
fn py_subs(py: Python<'_>, expr: PyRef<PyExpr>, mapping: &Bound<'_, PyDict>) -> PyResult<PyExpr> {
    let pool_py = expr.pool.clone_ref(py);
    let mut map: HashMap<ExprId, ExprId> = HashMap::new();
    for (k, v) in mapping.iter() {
        let key_id = coerce_substituent(&pool_py, &k, py)?;
        let val_id = coerce_substituent(&pool_py, &v, py)?;
        map.insert(key_id, val_id);
    }
    let result_id = {
        let pool = pool_py.borrow(py);
        guard_depth(&pool.inner, expr.id)?;
        let substituted = core_subs(expr.id, &map, &pool.inner);
        core_fold_predicates(substituted, &pool.inner)
    };
    Ok(PyExpr {
        id: result_id,
        pool: pool_py,
    })
}

/// Returns the alkahest-core version string.
#[pyfunction]
fn version() -> &'static str {
    alkahest_core::version()
}

// ---------------------------------------------------------------------------
// Phase 14: grad — reverse-mode AD
// ---------------------------------------------------------------------------

/// `alkahest.grad(expr, vars)` — compute all partial derivatives at once.
///
/// Returns a list of `Expr` objects `[∂expr/∂vars[0], ∂expr/∂vars[1], …]`.
///
/// Uses reverse-mode (adjoint) accumulation: O(DAG size) regardless of
/// the number of variables, vs. O(#vars × DAG size) for repeated `diff`.
/// Raises `DiffError` (`E-DIFF-001`) for a function with no derivative rule.
#[pyfunction]
#[pyo3(name = "grad")]
fn py_grad(py: Python<'_>, expr: PyRef<PyExpr>, vars: Vec<PyRef<PyExpr>>) -> PyResult<Vec<PyExpr>> {
    same_pool!("grad"; expr, vars);
    let pool_py = expr.pool.clone_ref(py);
    let var_ids: Vec<ExprId> = vars.iter().map(|v| v.id).collect();
    let grads = {
        let pool = pool_py.borrow(py);
        // Reverse-mode is the shallowest walker in the library: its post-order
        // DFS overflowed an 8 MiB stack at depth 4 687 (see kernel::depth).
        guard_depth(&pool.inner, expr.id)?;
        // `try_grad`, not `grad`: a node with no derivative rule must raise
        // `DiffError`, not come back as a partial of `0` (or `NaN`).
        core_try_grad(expr.id, &var_ids, &pool.inner).map_err(diff_error_to_py)?
    };
    Ok(grads
        .into_iter()
        .map(|id| PyExpr {
            id,
            pool: pool_py.clone_ref(py),
        })
        .collect())
}

// ---------------------------------------------------------------------------
// Undefined functions: Euler–Lagrange, functions → symbols, replace_function
// ---------------------------------------------------------------------------

fn undefined_error_to_py(e: alkahest_core::diff::UndefinedFunctionError) -> PyErr {
    Python::attach(|py| {
        let exc_type = py.get_type::<PyDiffError>();
        make_structured_err(py, &exc_type, &e)
    })
}

/// Private: whether `name` is an undefined function name (no built-in,
/// registered or reserved meaning) — the Python parser's declaration check.
#[pyfunction]
fn _is_undefined_function_name(name: &str) -> bool {
    alkahest_core::diff::is_undefined_function_name(name)
}

/// `alkahest.euler_lagrange(L, coords, t)` — the Euler–Lagrange equations.
///
/// ``coords`` are applied undefined functions ``[q1(t), q2(t), …]`` (built
/// with ``pool.func("q1", [t])``); ``L`` is written with them and their time
/// derivatives (``diff(q1, t)``).  Returns one expression per coordinate, to be
/// read as ``= 0``::
///
///     d/dt(∂L/∂q̇ᵢ) − ∂L/∂qᵢ
///
/// (higher derivatives in ``L`` contribute the Euler–Poisson terms).  Pass the
/// result through :func:`functions_to_symbols` to solve for the accelerations.
///
/// Raises ``DiffError``: ``E-DIFF-005`` when a coordinate is not an undefined
/// function applied to arguments, ``E-DIFF-007`` when it is not a function of
/// ``t`` alone, ``E-DIFF-001`` when ``L`` contains a function with no
/// derivative rule.
#[pyfunction]
#[pyo3(name = "euler_lagrange")]
fn py_euler_lagrange(
    py: Python<'_>,
    lagrangian: PyRef<PyExpr>,
    coords: Vec<PyRef<PyExpr>>,
    t: PyRef<PyExpr>,
) -> PyResult<Vec<PyExpr>> {
    same_pool!("euler_lagrange"; lagrangian, coords, t);
    let pool_py = lagrangian.pool.clone_ref(py);
    let ids: Vec<ExprId> = coords.iter().map(|c| c.id).collect();
    let eoms = {
        let pool = pool_py.borrow(py);
        guard_depth(&pool.inner, lagrangian.id)?;
        alkahest_core::diff::euler_lagrange(lagrangian.id, &ids, t.id, &pool.inner)
            .map_err(undefined_error_to_py)?
    };
    Ok(eoms
        .into_iter()
        .map(|id| PyExpr {
            id,
            pool: pool_py.clone_ref(py),
        })
        .collect())
}

/// `alkahest.functions_to_symbols(exprs, funcs, t, domain=None)` — replace
/// ``q(t)``, ``q'(t)``, ``q''(t)``, … by plain symbols.
///
/// ``exprs`` is an ``Expr`` or a list of them; ``funcs`` the applied
/// undefined functions ``[q1(t), …]``.  Every ``qᵢ(t)`` and every derivative
/// of it that occurs becomes a fresh symbol named ``q``, ``q_dot``,
/// ``q_ddot``, ``q_d3``, … (a trailing ``_`` is added while the name is taken
/// by a symbol already in ``exprs``), in ``domain`` (default real).
///
/// Returns ``(new_exprs, mapping)`` where ``new_exprs`` has the shape of
/// ``exprs`` and ``mapping`` is a dict ``{node: symbol}``;
/// ``subs(e, {s: n for n, s in mapping.items()})`` undoes the rewrite.
///
/// Raises ``DiffError`` (``E-DIFF-005`` / ``E-DIFF-007``) for an entry of
/// ``funcs`` that is not an undefined function of ``t`` alone.
#[pyfunction]
#[pyo3(name = "functions_to_symbols", signature = (exprs, funcs, t, domain=None))]
fn py_functions_to_symbols(
    py: Python<'_>,
    exprs: &Bound<'_, PyAny>,
    funcs: Vec<PyRef<PyExpr>>,
    t: PyRef<PyExpr>,
    domain: Option<&Bound<'_, PyAny>>,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let single = exprs.extract::<PyRef<PyExpr>>().is_ok();
    let list: Vec<PyRef<PyExpr>> = if single {
        vec![exprs.extract::<PyRef<PyExpr>>()?]
    } else {
        exprs.extract()?
    };
    same_pool!("functions_to_symbols"; t, funcs, list);
    let dom = match domain.filter(|o| !o.is_none()) {
        Some(d) => parse_domain_arg(Some(d))?,
        None => Domain::Real,
    };
    let pool_py = t.pool.clone_ref(py);
    let ids: Vec<ExprId> = list.iter().map(|e| e.id).collect();
    let fids: Vec<ExprId> = funcs.iter().map(|e| e.id).collect();
    let (out, table) = {
        let pool = pool_py.borrow(py);
        guard_depth_all(&pool.inner, &ids)?;
        alkahest_core::diff::functions_to_symbols(&ids, &fids, t.id, dom, &pool.inner)
            .map_err(undefined_error_to_py)?
    };
    let wrap = |id: ExprId| {
        PyExpr {
            id,
            pool: pool_py.clone_ref(py),
        }
        .to_py_any(py)
    };
    let mapping = PyDict::new(py);
    for entry in table {
        mapping.set_item(wrap(entry.node), wrap(entry.symbol))?;
    }
    let out_obj = if single {
        wrap(out[0])
    } else {
        PyList::new(py, out.into_iter().map(wrap))?.into_py_any(py)?
    };
    Ok((out_obj, mapping.into_py_any(py)?))
}

/// `alkahest.replace_function(expr, pattern, body)` — substitute a definition
/// for an undefined function everywhere, derivatives included.
///
/// ``pattern`` is ``f(x1, …, xn)`` with distinct variables and ``body`` an
/// expression in them.  Every ``f(u…)`` becomes ``body`` at ``u…`` and every
/// derivative of ``f`` becomes the matching derivative of ``body`` at ``u…``
/// (SymPy's ``subs(f, Lambda(x, body)).doit()``).  :func:`subs` with the key
/// ``f(x…)`` does the same, but only at that exact argument.
///
/// Raises ``DiffError`` ``E-DIFF-005`` when ``pattern`` is not an undefined
/// function applied to distinct variables.
#[pyfunction]
#[pyo3(name = "replace_function")]
fn py_replace_function(
    py: Python<'_>,
    expr: PyRef<PyExpr>,
    pattern: PyRef<PyExpr>,
    body: PyRef<PyExpr>,
) -> PyResult<PyExpr> {
    same_pool!("replace_function"; expr, pattern, body);
    let pool_py = expr.pool.clone_ref(py);
    let id = {
        let pool = pool_py.borrow(py);
        guard_depth(&pool.inner, expr.id)?;
        alkahest_core::diff::replace_function(expr.id, pattern.id, body.id, &pool.inner)
            .map_err(undefined_error_to_py)?
    };
    Ok(PyExpr { id, pool: pool_py })
}

// ---------------------------------------------------------------------------
// Phase 15: Matrix and jacobian
// ---------------------------------------------------------------------------

#[pyclass(name = "Matrix", subclass)]
struct PyMatrix {
    inner: Matrix,
    pool: Py<PyExprPool>,
}

#[pymethods]
impl PyMatrix {
    // Allow Matrix([[expr, expr], [expr, expr]]) in addition to from_rows.
    #[new]
    fn __new__(py: Python<'_>, rows: Vec<Vec<Bound<'_, PyAny>>>) -> PyResult<PyMatrix> {
        PyMatrix::from_rows(py, rows)
    }

    /// Build a matrix from a 2D list of entries.
    ///
    /// Each entry may be an :class:`Expr`, :class:`DerivedResult`, or a
    /// Python number (``int``, ``fractions.Fraction``, ``float``). Numbers are
    /// coerced exactly — ``Fraction(1, 3)`` is the rational ``1/3`` — into the
    /// same :class:`ExprPool` as the first :class:`Expr`/``DerivedResult``
    /// found anywhere in `rows` (consistent with how arithmetic operators
    /// coerce scalars). An all-number matrix such as ``[[1, 2], [3, 4]]``
    /// uses the pool of the active ``alkahest.context(pool=...)``, or
    /// :func:`alkahest.default_pool` outside one.
    #[staticmethod]
    fn from_rows(py: Python<'_>, rows: Vec<Vec<Bound<'_, PyAny>>>) -> PyResult<PyMatrix> {
        if rows.is_empty() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Matrix must have at least one row",
            ));
        }
        // Before the pool search: `[[]]` has no entry to find a pool in, and
        // reporting that as "could not determine an ExprPool" (a TypeError)
        // hides the actual mistake — a matrix with no columns.
        if rows.iter().any(|r| r.is_empty()) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Matrix must have at least one column (a row is empty)",
            ));
        }
        // The pool is that of the first entry that is an `Expr` (or
        // `DerivedResult`) other than a closed default-pool value; else of the
        // first `Expr` entry at all; else — an all-number matrix such as
        // `[[1, 2], [3, 4]]` — the ambient pool (`alkahest.context(pool=...)`,
        // then `alkahest.default_pool()`). Closed default-pool values
        // (`alkahest.pi`) are copied into whichever pool that is.
        let mut pool_py: Option<Py<PyExprPool>> = None;
        let mut settled = false;
        for entry in rows.iter().flatten() {
            let e = if let Ok(e) = entry.extract::<PyRef<PyExpr>>() {
                e.clone()
            } else if let Ok(dr) = entry.cast::<PyDerivedResult>() {
                dr.borrow().value.clone()
            } else {
                continue;
            };
            let movable = is_default_pool(py, &e.pool) && {
                let p = e.pool.borrow(py);
                expr_is_closed(&p.inner, e.id)
            };
            if !movable {
                pool_py = Some(e.pool.clone_ref(py));
                settled = true;
            } else if pool_py.is_none() {
                pool_py = Some(e.pool.clone_ref(py));
            }
            if settled {
                break;
            }
        }
        let pool_py = match pool_py {
            Some(p) => p,
            None => ambient_pool(py)?,
        };
        let data: Vec<Vec<ExprId>> = rows
            .iter()
            .map(|row| {
                row.iter()
                    .map(|entry| coerce_substituent(&pool_py, entry, py))
                    .collect::<PyResult<Vec<ExprId>>>()
            })
            .collect::<PyResult<Vec<Vec<ExprId>>>>()?;
        let m = Matrix::new(data).map_err(plain_matrix_error)?;
        Ok(PyMatrix {
            inner: m,
            pool: pool_py,
        })
    }

    #[getter]
    fn rows(&self) -> usize {
        self.inner.rows
    }

    #[getter]
    fn cols(&self) -> usize {
        self.inner.cols
    }

    /// Shape of the matrix as a ``(rows, cols)`` tuple.
    fn shape(&self) -> (usize, usize) {
        (self.inner.rows, self.inner.cols)
    }

    /// Pickle support: the entries as one expression DAG (see
    /// `Expr.__reduce__`) plus the shape.
    fn __reduce__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let bytes = {
            let pool = self.pool.borrow(py);
            alkahest_core::kernel::pool_persist::dag_to_bytes(&pool.inner, self.inner.entries())
        };
        let helper = py.import("alkahest._pickle")?.getattr("_reduce_matrix")?;
        Ok(helper
            .call1((
                self.pool.clone_ref(py),
                pyo3::types::PyBytes::new(py, &bytes),
                self.inner.rows,
                self.inner.cols,
            ))?
            .unbind())
    }

    /// Rebuild a matrix pickled by `__reduce__` into `pool`. Private.
    #[staticmethod]
    fn _from_pickle(
        py: Python<'_>,
        pool: Py<PyExprPool>,
        data: &[u8],
        rows: usize,
        cols: usize,
    ) -> PyResult<PyMatrix> {
        let ids = {
            let p = pool.borrow(py);
            alkahest_core::kernel::pool_persist::dag_from_bytes(&p.inner, data)
                .map_err(io_error_to_py)?
        };
        if rows == 0 || cols == 0 || rows.checked_mul(cols) != Some(ids.len()) {
            return Err(PyValueError::new_err(format!(
                "pickled Matrix has shape {rows}x{cols} but {} entries",
                ids.len()
            )));
        }
        let nested: Vec<Vec<ExprId>> = ids.chunks(cols).map(|r| r.to_vec()).collect();
        let m = Matrix::new(nested).map_err(plain_matrix_error)?;
        Ok(PyMatrix { inner: m, pool })
    }

    /// Sum of diagonal entries (trace).
    fn trace(&self, py: Python<'_>) -> PyResult<PyExpr> {
        if self.inner.rows != self.inner.cols {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "trace() requires a square matrix",
            ));
        }
        let pool = self.pool.borrow(py);
        let diag: Vec<ExprId> = (0..self.inner.rows).map(|i| self.inner.get(i, i)).collect();
        let id = pool.inner.add(diag);
        drop(pool);
        Ok(PyExpr {
            id,
            pool: self.pool.clone_ref(py),
        })
    }

    fn get(&self, py: Python<'_>, r: &Bound<'_, PyAny>, c: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        // A negative or huge subscript is out of range like any other, so it
        // is the same `IndexError` — not PyO3's `OverflowError`.
        let (rows, cols) = (self.inner.rows, self.inner.cols);
        let (Some(r), Some(c)) = (int_arg::<usize>(r)?, int_arg::<usize>(c)?) else {
            return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                "matrix index ({r}, {c}) out of range for a {rows}x{cols} matrix"
            )));
        };
        // `Matrix::get` indexes `data[r * cols + c]` with no bounds check, so
        // an out-of-range subscript was a panic — a `BaseException` on the
        // Python side — rather than the `IndexError` a caller expects.  Note
        // `r * cols` also wraps in release, which would have silently returned
        // a different element for huge `r`.
        let (rows, cols) = (self.inner.rows, self.inner.cols);
        if r >= rows || c >= cols {
            return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                "matrix index ({r}, {c}) out of range for a {rows}x{cols} matrix"
            )));
        }
        Ok(PyExpr {
            id: self.inner.get(r, c),
            pool: self.pool.clone_ref(py),
        })
    }

    fn transpose(&self, py: Python<'_>) -> PyMatrix {
        PyMatrix {
            inner: self.inner.transpose(),
            pool: self.pool.clone_ref(py),
        }
    }

    fn __add__(&self, py: Python<'_>, other: PyRef<PyMatrix>) -> PyResult<PyMatrix> {
        same_pool!("Matrix.__add__"; self.pool, other.pool);
        let pool = self.pool.borrow(py);
        let m = self
            .inner
            .add(&other.inner, &pool.inner)
            .map_err(plain_matrix_error)?;
        drop(pool);
        Ok(PyMatrix {
            inner: m,
            pool: self.pool.clone_ref(py),
        })
    }

    fn __sub__(&self, py: Python<'_>, other: PyRef<PyMatrix>) -> PyResult<PyMatrix> {
        same_pool!("Matrix.__sub__"; self.pool, other.pool);
        let pool = self.pool.borrow(py);
        let m = self
            .inner
            .sub(&other.inner, &pool.inner)
            .map_err(plain_matrix_error)?;
        drop(pool);
        Ok(PyMatrix {
            inner: m,
            pool: self.pool.clone_ref(py),
        })
    }

    fn __matmul__(&self, py: Python<'_>, other: PyRef<PyMatrix>) -> PyResult<PyMatrix> {
        self.matmul_impl(py, &other)
    }

    /// `other @ self` (only reached when `other` is a `Matrix` that did not
    /// itself handle `@`). Provided for symmetry with `__matmul__`.
    fn __rmatmul__(&self, py: Python<'_>, other: PyRef<PyMatrix>) -> PyResult<PyMatrix> {
        other.matmul_impl(py, self)
    }

    /// `self * other`.
    ///
    /// Follows the SymPy / CAS convention: if `other` is a :class:`Matrix`,
    /// this is the **matrix product** (identical to ``self @ other``, with the
    /// same inner-dimension check). If `other` is a scalar — an :class:`Expr`,
    /// :class:`DerivedResult`, Python ``int``, or ``float`` — every entry is
    /// scaled by it. There is no elementwise (Hadamard) product on ``*``; use
    /// :meth:`hadamard` for that.
    fn __mul__(&self, other: &Bound<'_, PyAny>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        if let Ok(rhs) = other.cast::<PyMatrix>() {
            return self.matmul_impl(py, &rhs.borrow())?.into_py_any(py);
        }
        match self.coerce_matrix_scalar(other, py)? {
            Some(scalar) => Ok(self.scale_impl(py, scalar).into_py_any(py)?),
            None => Ok(py.NotImplemented()),
        }
    }

    /// `other * self` — scalar multiplication with the scalar on the left
    /// (e.g. ``2 * A`` or ``expr * A``). Matrix-on-the-left products are
    /// handled by the left operand's ``*`` / ``@``.
    fn __rmul__(&self, other: &Bound<'_, PyAny>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match self.coerce_matrix_scalar(other, py)? {
            Some(scalar) => Ok(self.scale_impl(py, scalar).into_py_any(py)?),
            None => Ok(py.NotImplemented()),
        }
    }

    /// Matrix product ``self @ other`` (SymPy-style named alias).
    ///
    /// Same result as ``self @ other`` and ``self * other``. Raises a
    /// `MatrixError` (E-MAT-001) if the inner dimensions do not match.
    fn multiply(&self, py: Python<'_>, other: PyRef<PyMatrix>) -> PyResult<PyMatrix> {
        self.matmul_impl(py, &other)
    }

    /// Scale every entry by `scalar` (an :class:`Expr`, :class:`DerivedResult`,
    /// Python ``int``, or ``float``). Same as ``self * scalar``.
    fn scalar_mul(&self, other: &Bound<'_, PyAny>, py: Python<'_>) -> PyResult<PyMatrix> {
        match self.coerce_matrix_scalar(other, py)? {
            Some(scalar) => Ok(self.scale_impl(py, scalar)),
            None => Err(PyTypeError::new_err(
                "scalar_mul expects a scalar (Expr, DerivedResult, int, or float)",
            )),
        }
    }

    /// Elementwise (Hadamard) product — multiply corresponding entries.
    ///
    /// Requires both matrices to have the same shape. This is *not* the
    /// matrix product; use ``@`` / ``*`` / :meth:`multiply` for that. Exposed
    /// only as a named method (never on an operator) so ``*`` unambiguously
    /// means the matrix product, per the CAS convention.
    fn hadamard(&self, py: Python<'_>, other: PyRef<PyMatrix>) -> PyResult<PyMatrix> {
        same_pool!("Matrix.hadamard"; self.pool, other.pool);
        if self.inner.rows != other.inner.rows || self.inner.cols != other.inner.cols {
            return Err(plain_matrix_error(MatrixError::DimensionMismatch {
                msg: format!(
                    "cannot take Hadamard product of {}×{} and {}×{}: shapes must match",
                    self.inner.rows, self.inner.cols, other.inner.rows, other.inner.cols
                ),
            }));
        }
        let pool = self.pool.borrow(py);
        let rows = self.inner.rows;
        let cols = self.inner.cols;
        let data: Vec<Vec<ExprId>> = (0..rows)
            .map(|r| {
                (0..cols)
                    .map(|c| {
                        pool.inner
                            .mul(vec![self.inner.get(r, c), other.inner.get(r, c)])
                    })
                    .collect()
            })
            .collect();
        drop(pool);
        let m = Matrix::new(data).map_err(plain_matrix_error)?;
        Ok(PyMatrix {
            inner: m,
            pool: self.pool.clone_ref(py),
        })
    }

    /// ``self ** n`` for a non-negative integer `n` (repeated matrix product).
    ///
    /// ``A ** 0`` is the identity matrix of the same size; ``A ** 1`` is `A`;
    /// ``A ** n`` is ``A @ A @ ... @ A`` (`n` factors). Requires a square
    /// matrix. Negative or non-integer exponents raise `TypeError`.
    fn __pow__(
        &self,
        py: Python<'_>,
        exp: &Bound<'_, PyAny>,
        modulo: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        if !modulo.is_none() {
            return Ok(py.NotImplemented());
        }
        let n: i64 = match exp.extract::<i64>() {
            Ok(n) => n,
            Err(_) => return Ok(py.NotImplemented()),
        };
        if n < 0 {
            return Err(PyTypeError::new_err(
                "matrix power requires a non-negative integer exponent (matrix inverse for \
                 negative powers is not supported via **; use .inverse())",
            ));
        }
        if self.inner.rows != self.inner.cols {
            return Err(plain_matrix_error(MatrixError::DimensionMismatch {
                msg: format!(
                    "cannot raise a non-square {}×{} matrix to a power",
                    self.inner.rows, self.inner.cols
                ),
            }));
        }
        let pool = self.pool.borrow(py);
        // `A**0` is the identity; for `n >= 1` start from `A` (not `I @ A`) so
        // that `A**1` is exactly `A` and `A**n` matches `A @ A @ ... @ A`.
        let mut acc = if n == 0 {
            Matrix::identity(self.inner.rows, &pool.inner)
        } else {
            self.inner.clone()
        };
        for _ in 1..n {
            acc = acc
                .mul(&self.inner, &pool.inner)
                .map_err(plain_matrix_error)?;
        }
        drop(pool);
        PyMatrix {
            inner: acc,
            pool: self.pool.clone_ref(py),
        }
        .into_py_any(py)
    }

    fn det(&self, py: Python<'_>) -> PyResult<PyExpr> {
        let pool = self.pool.borrow(py);
        // GIL released for the core call; see `py_integrate`.
        let (inner, pool_ref) = (&self.inner, &pool.inner);
        let (out, side) = core_call(|| py.detach(|| inner.det(pool_ref)));
        let d = out.map_err(|e| matrix_error_to_py(e, side))?;
        drop(pool);
        Ok(PyExpr {
            id: d,
            pool: self.pool.clone_ref(py),
        })
    }

    /// `det(λI − M)` and the fresh λ symbol (`Expr`) used in that polynomial.
    fn characteristic_polynomial_lambda_minus_m(
        &self,
        py: Python<'_>,
    ) -> PyResult<(PyExpr, PyExpr)> {
        let pool = self.pool.borrow(py);
        guard_depth_all(&pool.inner, self.inner.entries())?;
        // GIL released for the core call; see `py_integrate`.
        let (inner, pool_ref) = (&self.inner, &pool.inner);
        let (out, side) =
            core_call(|| py.detach(|| inner.characteristic_polynomial_lambda_minus_m(pool_ref)));
        let (poly, lam) = out.map_err(|e| eigen_error_to_py(e, side))?;
        drop(pool);
        let pq = self.pool.clone_ref(py);
        Ok((
            PyExpr {
                id: poly,
                pool: pq.clone_ref(py),
            },
            PyExpr { id: lam, pool: pq },
        ))
    }

    /// Dictionary mapping each eigenvalue expression to its algebraic multiplicity.
    ///
    /// With ``real_form=True`` (the default) each eigenvalue is rewritten by
    /// :func:`to_real_form` — ``sqrt(4*a**2)`` becomes ``2*abs(a)``, a root
    /// written through ``sqrt`` of a provably non-negative square loses its
    /// radical — but only where the imaginary part is *proved* zero; a
    /// genuinely complex eigenvalue (``±I`` of a rotation) is returned as is.
    /// Eigenvalues that coincide after the rewrite have their multiplicities
    /// added.  ``real_form=False`` returns the raw spectrum.
    #[pyo3(signature = (real_form=true))]
    fn eigenvals(&self, py: Python<'_>, real_form: bool) -> PyResult<Py<PyAny>> {
        let pool = self.pool.borrow(py);
        guard_depth_all(&pool.inner, self.inner.entries())?;
        // GIL released for the core call; see `py_integrate`.
        let (inner, pool_ref) = (&self.inner, &pool.inner);
        let (out, side) = core_call(|| py.detach(|| inner.eigenvalues(pool_ref)));
        let mut pairs = out.map_err(|e| eigen_error_to_py(e, side))?;
        if real_form {
            let mut merged: Vec<(ExprId, usize)> = Vec::with_capacity(pairs.len());
            for (e, mult) in pairs {
                let e = if alkahest_core::simplify::real_form::may_need_real_form(e, pool_ref) {
                    alkahest_core::simplify::to_real_form(
                        e,
                        pool_ref,
                        &alkahest_core::simplify::AssumptionContext::new(),
                    )
                } else {
                    e
                };
                match merged.iter_mut().find(|(k, _)| *k == e) {
                    Some(slot) => slot.1 += mult,
                    None => merged.push((e, mult)),
                }
            }
            pairs = merged;
        }
        drop(pool);
        let out = PyDict::new(py);
        for (e, mult) in pairs {
            let key = PyExpr {
                id: e,
                pool: self.pool.clone_ref(py),
            }
            .into_py_any(py)?;
            out.set_item(key, mult)?;
        }
        Ok(out.into())
    }

    /// SymPy-style triples `(eigenvalue, multiplicity, [column eigenvectors …])`.
    fn eigenvects(&self, py: Python<'_>) -> PyResult<Vec<(PyExpr, usize, Vec<PyMatrix>)>> {
        let pool = self.pool.borrow(py);
        guard_depth_all(&pool.inner, self.inner.entries())?;
        // GIL released for the core call; see `py_integrate`.
        let (inner, pool_ref) = (&self.inner, &pool.inner);
        let (out, side) = core_call(|| py.detach(|| inner.eigenvectors(pool_ref)));
        let triples = out.map_err(|e| eigen_error_to_py(e, side))?;
        drop(pool);
        Ok(triples
            .into_iter()
            .map(|(e, mult, vecs)| {
                (
                    PyExpr {
                        id: e,
                        pool: self.pool.clone_ref(py),
                    },
                    mult,
                    vecs.into_iter()
                        .map(|m| PyMatrix {
                            inner: m,
                            pool: self.pool.clone_ref(py),
                        })
                        .collect(),
                )
            })
            .collect())
    }

    /// `(P, D)` with `M @ P == P @ D` when the matrix is diagonalizable.
    fn diagonalize(&self, py: Python<'_>) -> PyResult<(PyMatrix, PyMatrix)> {
        let pool = self.pool.borrow(py);
        guard_depth_all(&pool.inner, self.inner.entries())?;
        // GIL released for the core call; see `py_integrate`.
        let (inner, pool_ref) = (&self.inner, &pool.inner);
        let (out, side) = core_call(|| py.detach(|| inner.diagonalize(pool_ref)));
        let (p, d) = out.map_err(|e| eigen_error_to_py(e, side))?;
        drop(pool);
        let pq = self.pool.clone_ref(py);
        Ok((
            PyMatrix {
                inner: p,
                pool: pq.clone_ref(py),
            },
            PyMatrix { inner: d, pool: pq },
        ))
    }

    fn nullspace(&self, py: Python<'_>) -> PyResult<Vec<PyMatrix>> {
        let pool = self.pool.borrow(py);
        guard_depth_all(&pool.inner, self.inner.entries())?;
        // GIL released for the core call; see `py_integrate`.
        let (inner, pool_ref) = (&self.inner, &pool.inner);
        let (out, side) = core_call(|| py.detach(|| inner.nullspace(pool_ref)));
        let bas = out.map_err(|e| linear_algebra_error_to_py(e, side))?;
        drop(pool);
        Ok(bas
            .into_iter()
            .map(|m| PyMatrix {
                inner: m,
                pool: self.pool.clone_ref(py),
            })
            .collect())
    }

    /// Rank of the matrix.
    ///
    /// For symbolic entries this is the **generic** rank (over the field of
    /// rational functions in the parameters): ``Matrix([[a]]).rank()`` is ``1``
    /// for ``a ≠ 0``. The pivot hypotheses it rests on are listed by
    /// :func:`alkahest.matrix_rank_side_conditions`; the rank is exact where
    /// they all hold and an upper bound everywhere.
    fn rank(&self, py: Python<'_>) -> PyResult<usize> {
        // Cleared first, so a refused call leaves no earlier call's pivots.
        MATRIX_RANK_SIDE_CONDITIONS.with(|c| c.borrow_mut().clear());
        let pool = self.pool.borrow(py);
        guard_depth_all(&pool.inner, self.inner.entries())?;
        let (out, side) = core_call(|| self.inner.rank(&pool.inner));
        let r = out.map_err(|e| linear_algebra_error_to_py(e, side))?;
        capture_matrix_rank_side_conditions(&pool.inner);
        Ok(r)
    }

    fn rref(&self, py: Python<'_>) -> PyResult<PyMatrix> {
        MATRIX_RANK_SIDE_CONDITIONS.with(|c| c.borrow_mut().clear());
        let pool = self.pool.borrow(py);
        guard_depth_all(&pool.inner, self.inner.entries())?;
        // GIL released for the core call; see `py_integrate`.
        let (inner, pool_ref) = (&self.inner, &pool.inner);
        let (out, side) = core_call(|| py.detach(|| inner.rref(pool_ref)));
        let r = out.map_err(|e| linear_algebra_error_to_py(e, side))?;
        capture_matrix_rank_side_conditions(&pool.inner);
        drop(pool);
        Ok(PyMatrix {
            inner: r,
            pool: self.pool.clone_ref(py),
        })
    }

    fn column_space(&self, py: Python<'_>) -> PyResult<Vec<PyMatrix>> {
        let pool = self.pool.borrow(py);
        guard_depth_all(&pool.inner, self.inner.entries())?;
        // GIL released for the core call; see `py_integrate`.
        let (inner, pool_ref) = (&self.inner, &pool.inner);
        let (out, side) = core_call(|| py.detach(|| inner.column_space(pool_ref)));
        let bas = out.map_err(|e| linear_algebra_error_to_py(e, side))?;
        drop(pool);
        Ok(bas
            .into_iter()
            .map(|m| PyMatrix {
                inner: m,
                pool: self.pool.clone_ref(py),
            })
            .collect())
    }

    fn row_space(&self, py: Python<'_>) -> PyResult<Vec<PyMatrix>> {
        let pool = self.pool.borrow(py);
        guard_depth_all(&pool.inner, self.inner.entries())?;
        // GIL released for the core call; see `py_integrate`.
        let (inner, pool_ref) = (&self.inner, &pool.inner);
        let (out, side) = core_call(|| py.detach(|| inner.row_space(pool_ref)));
        let bas = out.map_err(|e| linear_algebra_error_to_py(e, side))?;
        drop(pool);
        Ok(bas
            .into_iter()
            .map(|m| PyMatrix {
                inner: m,
                pool: self.pool.clone_ref(py),
            })
            .collect())
    }

    fn lu(&self, py: Python<'_>) -> PyResult<(PyMatrix, PyMatrix, Vec<usize>)> {
        let pool = self.pool.borrow(py);
        guard_depth_all(&pool.inner, self.inner.entries())?;
        // GIL released for the core call; see `py_integrate`.
        let (inner, pool_ref) = (&self.inner, &pool.inner);
        let (out, side) = core_call(|| py.detach(|| inner.lu(pool_ref)));
        let lu = out.map_err(|e| linear_algebra_error_to_py(e, side))?;
        drop(pool);
        let pq = self.pool.clone_ref(py);
        Ok((
            PyMatrix {
                inner: lu.l,
                pool: pq.clone_ref(py),
            },
            PyMatrix {
                inner: lu.u,
                pool: pq,
            },
            lu.perm,
        ))
    }

    fn qr(&self, py: Python<'_>) -> PyResult<(PyMatrix, PyMatrix)> {
        let pool = self.pool.borrow(py);
        guard_depth_all(&pool.inner, self.inner.entries())?;
        // GIL released for the core call; see `py_integrate`.
        let (inner, pool_ref) = (&self.inner, &pool.inner);
        let (out, side) = core_call(|| py.detach(|| inner.qr(pool_ref)));
        let qr = out.map_err(|e| linear_algebra_error_to_py(e, side))?;
        drop(pool);
        let pq = self.pool.clone_ref(py);
        Ok((
            PyMatrix {
                inner: qr.q,
                pool: pq.clone_ref(py),
            },
            PyMatrix {
                inner: qr.r,
                pool: pq,
            },
        ))
    }

    fn cholesky(&self, py: Python<'_>) -> PyResult<PyMatrix> {
        let pool = self.pool.borrow(py);
        guard_depth_all(&pool.inner, self.inner.entries())?;
        // GIL released for the core call; see `py_integrate`.
        let (inner, pool_ref) = (&self.inner, &pool.inner);
        let (out, side) = core_call(|| py.detach(|| inner.cholesky(pool_ref)));
        let l = out.map_err(|e| linear_algebra_error_to_py(e, side))?;
        drop(pool);
        Ok(PyMatrix {
            inner: l,
            pool: self.pool.clone_ref(py),
        })
    }

    fn jordan_form(&self, py: Python<'_>) -> PyResult<(PyMatrix, PyMatrix)> {
        let pool = self.pool.borrow(py);
        guard_depth_all(&pool.inner, self.inner.entries())?;
        // GIL released for the core call; see `py_integrate`.
        let (inner, pool_ref) = (&self.inner, &pool.inner);
        let (out, side) = core_call(|| py.detach(|| inner.jordan_form(pool_ref)));
        let (p, j) = out.map_err(|e| linear_algebra_error_to_py(e, side))?;
        drop(pool);
        let pq = self.pool.clone_ref(py);
        Ok((
            PyMatrix {
                inner: p,
                pool: pq.clone_ref(py),
            },
            PyMatrix { inner: j, pool: pq },
        ))
    }

    fn rational_canonical_form(&self, py: Python<'_>) -> PyResult<(PyMatrix, PyMatrix)> {
        let pool = self.pool.borrow(py);
        guard_depth_all(&pool.inner, self.inner.entries())?;
        // GIL released for the core call; see `py_integrate`.
        let (inner, pool_ref) = (&self.inner, &pool.inner);
        let (out, side) = core_call(|| py.detach(|| inner.rational_canonical_form(pool_ref)));
        let (p, c) = out.map_err(|e| linear_algebra_error_to_py(e, side))?;
        drop(pool);
        let pq = self.pool.clone_ref(py);
        Ok((
            PyMatrix {
                inner: p,
                pool: pq.clone_ref(py),
            },
            PyMatrix { inner: c, pool: pq },
        ))
    }

    fn minimal_polynomial(&self, py: Python<'_>) -> PyResult<PyExpr> {
        let pool = self.pool.borrow(py);
        guard_depth_all(&pool.inner, self.inner.entries())?;
        // GIL released for the core call; see `py_integrate`.
        let (inner, pool_ref) = (&self.inner, &pool.inner);
        let (out, side) = core_call(|| py.detach(|| inner.minimal_polynomial(pool_ref)));
        let (poly, _lam) = out.map_err(|e| linear_algebra_error_to_py(e, side))?;
        drop(pool);
        Ok(PyExpr {
            id: poly,
            pool: self.pool.clone_ref(py),
        })
    }

    /// ``e^M``.
    ///
    /// Correct for a **defective** (non-diagonalizable) ``M`` as well as a
    /// diagonalizable one: ``Matrix([[0,1],[0,0]]).matrix_exp()`` is
    /// ``[[1,1],[0,1]]``, not the identity. The answer is checked against an
    /// independently computed ``e^M`` before it is returned, and withheld with
    /// ``LinearAlgebraError`` (``E-LINALG-011``) if the two disagree or if
    /// nothing could confirm the eigenvalue list is the spectrum.
    ///
    /// For a symbolic ``M`` whose eigenvalues can coincide — ``[[a,1],[0,b]]``
    /// at ``a = b`` — the generic answer is returned and the hypothesis it rests
    /// on is listed by :func:`alkahest.matrix_exp_side_conditions`.
    fn matrix_exp(&self, py: Python<'_>) -> PyResult<PyMatrix> {
        reset_matrix_exp_side_conditions();
        let pool = self.pool.borrow(py);
        guard_depth_all(&pool.inner, self.inner.entries())?;
        // GIL released for the core call; see `py_integrate`.
        let (inner, pool_ref) = (&self.inner, &pool.inner);
        let (out, side) = core_call(|| py.detach(|| inner.matrix_exp(pool_ref)));
        let expm = out.map_err(|e| linear_algebra_error_to_py(e, side))?;
        capture_matrix_exp_side_conditions(&pool.inner);
        drop(pool);
        Ok(PyMatrix {
            inner: expm,
            pool: self.pool.clone_ref(py),
        })
    }

    /// ``M⁻¹``.
    ///
    /// For a symbolic ``M`` the adjugate form ``adj(M)/det(M)`` is returned
    /// whenever ``det(M)`` is proven not to be the zero *function*; the
    /// genericity hypothesis that licenses it is listed by
    /// :func:`alkahest.matrix_inverse_side_conditions`.
    fn inverse(&self, py: Python<'_>) -> PyResult<PyMatrix> {
        MATRIX_INVERSE_SIDE_CONDITIONS.with(|c| c.borrow_mut().clear());
        let pool = self.pool.borrow(py);
        guard_depth_all(&pool.inner, self.inner.entries())?;
        // GIL released for the core call; see `py_integrate`.
        let (inner, pool_ref) = (&self.inner, &pool.inner);
        let (out, side) = core_call(|| py.detach(|| inner.inverse(pool_ref)));
        let inv = out.map_err(|e| matrix_error_to_py(e, side))?;
        let rendered: Vec<String> = alkahest_core::matrix::take_matrix_inverse_side_conditions()
            .iter()
            .map(|c| c.display_with(&pool.inner).to_string())
            .collect();
        MATRIX_INVERSE_SIDE_CONDITIONS.with(|c| *c.borrow_mut() = rendered);
        drop(pool);
        Ok(PyMatrix {
            inner: inv,
            pool: self.pool.clone_ref(py),
        })
    }

    fn simplify(&self, py: Python<'_>) -> PyMatrix {
        let pool = self.pool.borrow(py);
        // GIL released for the core call; see `py_integrate`.
        let (inner, pool_ref) = (&self.inner, &pool.inner);
        let m = py.detach(|| inner.simplify_entries(pool_ref));
        drop(pool);
        PyMatrix {
            inner: m,
            pool: self.pool.clone_ref(py),
        }
    }

    fn to_list(&self, py: Python<'_>) -> Vec<Vec<PyExpr>> {
        (0..self.inner.rows)
            .map(|r| {
                (0..self.inner.cols)
                    .map(|c| PyExpr {
                        id: self.inner.get(r, c),
                        pool: self.pool.clone_ref(py),
                    })
                    .collect()
            })
            .collect()
    }

    fn __repr__(&self, py: Python<'_>) -> String {
        let pool = self.pool.borrow(py);
        self.inner.display(&pool.inner)
    }
}

// Private (non-`#[pymethods]`) helpers shared by the multiplication surface.
impl PyMatrix {
    /// Matrix product `self @ other`, reused by `@`, `*`, `**`, and `multiply`.
    fn matmul_impl(&self, py: Python<'_>, other: &PyMatrix) -> PyResult<PyMatrix> {
        same_pool!("Matrix.__matmul__"; self.pool, other.pool);
        let pool = self.pool.borrow(py);
        let m = self
            .inner
            .mul(&other.inner, &pool.inner)
            .map_err(plain_matrix_error)?;
        drop(pool);
        Ok(PyMatrix {
            inner: m,
            pool: self.pool.clone_ref(py),
        })
    }

    /// Scale every entry by an already-coerced `ExprId` scalar.
    fn scale_impl(&self, py: Python<'_>, scalar: ExprId) -> PyMatrix {
        let pool = self.pool.borrow(py);
        let m = self.inner.scale(scalar, &pool.inner);
        drop(pool);
        PyMatrix {
            inner: m,
            pool: self.pool.clone_ref(py),
        }
    }

    /// Coerce `ob` into a scalar `ExprId` in this matrix's pool.
    ///
    /// Accepts `Expr`, `DerivedResult`, Python `int` (including bignum), and
    /// `float`. Returns `Ok(None)` for anything else so operators can fall
    /// back to `NotImplemented`. Pool mismatches raise (like the rest of the
    /// API).
    fn coerce_matrix_scalar(
        &self,
        ob: &Bound<'_, PyAny>,
        py: Python<'_>,
    ) -> PyResult<Option<ExprId>> {
        if let Ok(e) = ob.extract::<PyRef<PyExpr>>() {
            if !e.pool.is(&self.pool) {
                return Err(pool_mismatch_err());
            }
            return Ok(Some(e.id));
        }
        if let Ok(dr) = ob.cast::<PyDerivedResult>() {
            let dr = dr.borrow();
            if !dr.value.pool.is(&self.pool) {
                return Err(pool_mismatch_err());
            }
            return Ok(Some(dr.value.id));
        }
        let pool = self.pool.borrow(py);
        number_into_pool(&pool.inner, ob)
    }
}

/// `alkahest.jacobian(f_vec, x_vec)` — compute the Jacobian matrix.
#[pyfunction]
#[pyo3(name = "jacobian")]
fn py_jacobian(
    py: Python<'_>,
    f_vec: Vec<PyRef<PyExpr>>,
    x_vec: Vec<PyRef<PyExpr>>,
) -> PyResult<PyMatrix> {
    same_pool!("jacobian"; f_vec, x_vec);
    if f_vec.is_empty() || x_vec.is_empty() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "f_vec and x_vec must be non-empty",
        ));
    }
    let pool_py = f_vec[0].pool.clone_ref(py);
    let f_ids: Vec<ExprId> = f_vec.iter().map(|e| e.id).collect();
    let x_ids: Vec<ExprId> = x_vec.iter().map(|e| e.id).collect();
    let m = {
        let pool = pool_py.borrow(py);
        alkahest_core::check_expr_depths(&pool.inner, &f_ids).map_err(depth_error_to_py)?;
        core_jacobian(&f_ids, &x_ids, &pool.inner)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?
    };
    Ok(PyMatrix {
        inner: m,
        pool: pool_py,
    })
}

// ---------------------------------------------------------------------------
// Phase 16: ODE
// ---------------------------------------------------------------------------

/// Symbolic system of first-order ordinary differential equations.
///
/// Represents the system ``d(state_vars)/dt = rhs`` driven by ``time_var``.
///
/// Parameters
/// ----------
/// state_vars : list[Expr]
///     Symbolic state variables (e.g. ``[x, y]``).
/// rhs : list[Expr]
///     Right-hand side expressions, one per state variable.
/// time_var : Expr
///     The independent time variable.
///
/// Example::
///
///     p = alkahest.ExprPool()
///     t, x = p.symbol("t"), p.symbol("x")
///     ode = alkahest.ODE([x], [-x], t)   # dx/dt = -x
#[pyclass(name = "ODE")]
struct PyODE {
    inner: ODE,
    pool: Py<PyExprPool>,
}

#[pymethods]
impl PyODE {
    // Allow ODE([state_vars], [rhs], time_var) directly in addition to ODE.new(...)
    #[new]
    fn __new__(
        py: Python<'_>,
        state_vars: Vec<PyRef<PyExpr>>,
        rhs: Vec<PyRef<PyExpr>>,
        time_var: PyRef<PyExpr>,
    ) -> PyResult<PyODE> {
        same_pool!("ODE"; state_vars, rhs, time_var);
        PyODE::new(py, state_vars, rhs, time_var)
    }

    /// Build an explicit first-order system ``d(state_vars)/dt = rhs``.
    ///
    /// Parameters
    /// ----------
    /// state_vars : list[Expr]
    ///     Symbolic state variables.
    /// rhs : list[Expr]
    ///     Right-hand sides, one per state variable and in the same order.
    /// time_var : Expr
    ///     The independent variable.
    ///
    /// All three arguments are **positional**; there are no keyword forms.
    /// ``ODE(state_vars, rhs, time_var)`` is accepted as a synonym.
    /// For an implicit or constrained system use :class:`DAE` instead, and for
    /// a scalar higher-order equation use :func:`lower_to_first_order`.
    ///
    /// Example::
    ///
    ///     # Harmonic oscillator as a first-order system: x' = v, v' = -x
    ///     ode = alkahest.ODE.new([x, v], [v, -x], t)
    #[staticmethod]
    fn new(
        py: Python<'_>,
        state_vars: Vec<PyRef<PyExpr>>,
        rhs: Vec<PyRef<PyExpr>>,
        time_var: PyRef<PyExpr>,
    ) -> PyResult<PyODE> {
        same_pool!("ODE"; state_vars, rhs, time_var);
        let pool_py = time_var.pool.clone_ref(py);
        let state_ids: Vec<ExprId> = state_vars.iter().map(|e| e.id).collect();
        let rhs_ids: Vec<ExprId> = rhs.iter().map(|e| e.id).collect();
        let ode = {
            let pool = pool_py.borrow(py);
            // Every analysis of an ODE (autonomy, sensitivities, adjoints,
            // `dsolve_system`, the integrators) walks its right-hand sides
            // recursively, so a too-deep one is refused here, once.
            guard_depth_all(&pool.inner, &rhs_ids)?;
            guard_depth_all(&pool.inner, &state_ids)?;
            guard_depth(&pool.inner, time_var.id)?;
            ODE::new(state_ids, rhs_ids, time_var.id, &pool.inner).map_err(ode_error_to_py)?
        };
        Ok(PyODE {
            inner: ode,
            pool: pool_py,
        })
    }

    /// Build the first-order system equivalent to equations written with
    /// applied functions.
    ///
    /// Parameters
    /// ----------
    /// equations : list[Expr]
    ///     One expression per unknown, each read as ``= 0``, written with
    ///     ``y(t)`` and ``diff(y(t), t)`` (any order).  They must be affine in
    ///     the highest derivative of each unknown, with an invertible
    ///     coefficient matrix.
    /// functions : list[Expr]
    ///     The unknowns, ``[y(t), z(t), ...]`` (undefined functions of ``t``).
    /// time_var : Expr
    ///     The independent variable ``t``.
    ///
    /// The state of a function with highest derivative of order ``m`` is
    /// ``[y, y_dot, ...]`` (``m`` symbols named like
    /// :func:`functions_to_symbols` names them).  Refusals: ``E-DIFF-005/007``
    /// for an unknown that is not an undefined function of ``t``; ``E-ODE-030``
    /// when the system does not reduce (wrong equation count, an unknown that
    /// is never differentiated, a nonlinear or singular leading part, i.e. a
    /// DAE).  A leading coefficient that needs ``!= 0`` is refused here; pass
    /// those equations to :func:`dsolve_system`, which reports the condition.
    #[staticmethod]
    fn from_equations(
        py: Python<'_>,
        equations: Vec<PyRef<PyExpr>>,
        functions: Vec<PyRef<PyExpr>>,
        time_var: PyRef<PyExpr>,
    ) -> PyResult<PyODE> {
        same_pool!("ODE.from_equations"; equations, functions, time_var);
        let pool_py = time_var.pool.clone_ref(py);
        let sys = {
            let pool = pool_py.borrow(py);
            let eq_ids: Vec<ExprId> = equations.iter().map(|e| e.id).collect();
            let fn_ids: Vec<ExprId> = functions.iter().map(|e| e.id).collect();
            guard_depth_all(&pool.inner, &eq_ids)?;
            let sys = alkahest_core::experimental::ode_from_equations(
                &eq_ids,
                &fn_ids,
                time_var.id,
                &pool.inner,
            )
            .map_err(|e| {
                let exc_type = py.get_type::<PyOdeError>();
                make_structured_err(py, &exc_type, &e)
            })?;
            if !sys.side_conditions.is_empty() {
                let conds: Vec<String> = sys
                    .side_conditions
                    .iter()
                    .map(|c| render_side_condition_or_depth(&pool.inner, c))
                    .collect();
                return Err(PyValueError::new_err(format!(
                    "ODE.from_equations: the reduction to first order divides by {}; \
                     use dsolve_system(equations, functions=..., t=...), which reports \
                     the condition",
                    conds.join(", ")
                )));
            }
            sys
        };
        Ok(PyODE {
            inner: sys.ode,
            pool: pool_py,
        })
    }

    fn with_ic(&self, py: Python<'_>, var: PyRef<PyExpr>, value: PyRef<PyExpr>) -> PyResult<PyODE> {
        same_pool!("ODE.with_ic"; self.pool, var, value);
        guard_depth_all(&self.pool.borrow(py).inner, &[var.id, value.id])?;
        Ok(PyODE {
            inner: self.inner.clone().with_ic(var.id, value.id),
            pool: self.pool.clone_ref(py),
        })
    }

    /// Number of state variables (the order of the system).
    #[getter]
    fn order(&self) -> usize {
        self.inner.order()
    }

    fn is_autonomous(&self, py: Python<'_>) -> bool {
        let pool = self.pool.borrow(py);
        self.inner.is_autonomous(&pool.inner)
    }

    fn state_vars(&self, py: Python<'_>) -> Vec<PyExpr> {
        self.inner
            .state_vars
            .iter()
            .map(|&id| PyExpr {
                id,
                pool: self.pool.clone_ref(py),
            })
            .collect()
    }

    fn rhs(&self, py: Python<'_>) -> Vec<PyExpr> {
        self.inner
            .rhs
            .iter()
            .map(|&id| PyExpr {
                id,
                pool: self.pool.clone_ref(py),
            })
            .collect()
    }

    fn derivatives(&self, py: Python<'_>) -> Vec<PyExpr> {
        self.inner
            .derivatives
            .iter()
            .map(|&id| PyExpr {
                id,
                pool: self.pool.clone_ref(py),
            })
            .collect()
    }

    fn simplify_rhs(&self, py: Python<'_>) -> PyODE {
        let pool = self.pool.borrow(py);
        let new_ode = self.inner.simplify_rhs(&pool.inner);
        drop(pool);
        PyODE {
            inner: new_ode,
            pool: self.pool.clone_ref(py),
        }
    }

    fn __repr__(&self, py: Python<'_>) -> String {
        let pool = self.pool.borrow(py);
        format!("ODE(\n{}\n)", self.inner.display(&pool.inner))
    }
}

/// `alkahest.lower_to_first_order(var, rhs, order, time_var)` — lower a scalar
/// higher-order ODE to an equivalent first-order system.
///
/// Takes the *pieces* of the equation, not an :class:`ODE` object: the scalar
/// unknown, the right-hand side, the order of the derivative on the left, and
/// the independent variable.  All four are required and positional.
///
/// Parameters
/// ----------
/// var : Expr
///     The scalar unknown, e.g. ``x``.
/// rhs : Expr
///     Right-hand side of ``d^order(var)/dt^order = rhs``.
/// order : int
///     Order of the equation (``2`` for ``x''``).
/// time_var : Expr
///     The independent variable.
///
/// Returns
/// -------
/// ODE
///     A first-order system whose state is ``[var, var', …, var^(order-1)]``.
///
/// Example::
///
///     # x'' = -4x  →  [x' = x', (x')' = -4x]
///     ode = alkahest.lower_to_first_order(x, -4 * x, 2, t)
///     ode.order          # 2
#[pyfunction]
#[pyo3(name = "lower_to_first_order")]
fn py_lower_to_first_order(
    py: Python<'_>,
    var: PyRef<PyExpr>,
    rhs: PyRef<PyExpr>,
    order: usize,
    time_var: PyRef<PyExpr>,
) -> PyResult<PyODE> {
    same_pool!("lower_to_first_order"; var, rhs, time_var);
    let pool_py = var.pool.clone_ref(py);
    let scalar = ScalarODE {
        var: var.id,
        aux_vars: vec![],
        rhs: rhs.id,
        time_var: time_var.id,
        order,
    };
    let ode = {
        let pool = pool_py.borrow(py);
        core_lower_to_first_order(&scalar, &pool.inner).map_err(ode_error_to_py)?
    };
    Ok(PyODE {
        inner: ode,
        pool: pool_py,
    })
}

// ---------------------------------------------------------------------------
// Phase 19: Sensitivity analysis
// ---------------------------------------------------------------------------

#[pyclass(name = "SensitivitySystem")]
struct PySensitivitySystem {
    ode: PyODE,
    original_dim: usize,
    n_params: usize,
}

#[pymethods]
impl PySensitivitySystem {
    #[getter]
    fn extended_ode(&self, py: Python<'_>) -> PyODE {
        PyODE {
            inner: self.ode.inner.clone(),
            pool: self.ode.pool.clone_ref(py),
        }
    }

    #[getter]
    fn original_dim(&self) -> usize {
        self.original_dim
    }

    #[getter]
    fn n_params(&self) -> usize {
        self.n_params
    }

    fn __repr__(&self) -> String {
        format!(
            "SensitivitySystem(dim={}, n_params={})",
            self.original_dim, self.n_params
        )
    }
}

/// `alkahest.sensitivity_system(ode, params)` — build the forward sensitivity ODE.
#[pyfunction]
#[pyo3(name = "sensitivity_system")]
fn py_sensitivity_system(
    py: Python<'_>,
    ode: PyRef<PyODE>,
    params: Vec<PyRef<PyExpr>>,
) -> PyResult<PySensitivitySystem> {
    same_pool!("sensitivity_system"; ode, params);
    let pool_py = ode.pool.clone_ref(py);
    let param_ids: Vec<ExprId> = params.iter().map(|e| e.id).collect();
    let sys = {
        let pool = pool_py.borrow(py);
        core_sensitivity_system(&ode.inner, &param_ids, &pool.inner).map_err(ode_error_to_py)?
    };
    Ok(PySensitivitySystem {
        ode: PyODE {
            inner: sys.extended_ode,
            pool: pool_py,
        },
        original_dim: sys.original_dim,
        n_params: sys.n_params,
    })
}

/// `alkahest.adjoint_system(ode, objective_grad)` — build the adjoint ODE.
#[pyfunction]
#[pyo3(name = "adjoint_system")]
fn py_adjoint_system(
    py: Python<'_>,
    ode: PyRef<PyODE>,
    objective_grad: Vec<PyRef<PyExpr>>,
) -> PyResult<PyODE> {
    same_pool!("adjoint_system"; ode, objective_grad);
    let pool_py = ode.pool.clone_ref(py);
    let grad_ids: Vec<ExprId> = objective_grad.iter().map(|e| e.id).collect();
    let adj = {
        let pool = pool_py.borrow(py);
        core_adjoint_system(&ode.inner, &grad_ids, &pool.inner).map_err(ode_error_to_py)?
    };
    Ok(PyODE {
        inner: adj.adjoint_ode,
        pool: pool_py,
    })
}

// ---------------------------------------------------------------------------
// Phase 17: DAE
// ---------------------------------------------------------------------------

/// Symbolic differential-algebraic equation system.
///
/// A DAE is a system of implicit equations mixing differential and algebraic
/// constraints: ``F(t, variables, derivatives) = 0``.
///
/// Parameters (via :meth:`DAE.new`)
/// ---------------------------------
/// equations : list[Expr]
///     Implicit equations (each equals zero).
/// variables : list[Expr]
///     Algebraic and state variables.
/// derivatives : list[Expr]
///     Derivative expressions corresponding to ``variables``.
/// time_var : Expr
///     The independent time variable.
///
/// Use :func:`pantelides` to reduce the differential index before simulation.
///
/// Attributes
/// ----------
/// n_equations : int
/// n_variables : int
/// time_var : Expr
/// index : int | None
///     Differentiation index, set by :func:`pantelides` on the DAE it
///     returns; ``None`` on a DAE that has not been index-reduced.
///
/// Example::
///
///     p = alkahest.ExprPool()
///     t, x, dx = p.symbol("t"), p.symbol("x"), p.symbol("dx/dt")
///     dae = alkahest.DAE.new([dx - x], [x], [dx], t)   # x' = x
///     dae.equations()      # [-x + dx/dt]
#[pyclass(name = "DAE")]
struct PyDAE {
    inner: DAE,
    pool: Py<PyExprPool>,
}

#[pymethods]
impl PyDAE {
    /// Build a DAE from implicit equations.
    ///
    /// Parameters
    /// ----------
    /// equations : list[Expr]
    ///     Implicit equations, each meaning ``g = 0``.  Write ``x' = f`` as
    ///     ``dx - f``, using a *separate symbol* for the derivative.
    /// variables : list[Expr]
    ///     Dependent variables (state and algebraic).
    /// derivatives : list[Expr]
    ///     Symbol standing for the time derivative of ``variables[i]``, e.g.
    ///     ``pool.symbol("dx/dt")``.  Alkahest does not parse the name; the
    ///     positional pairing is what makes it a derivative.  It may be
    ///     *shorter* than ``variables``: the trailing variables are then
    ///     algebraic (their derivative, if ever needed, is named
    ///     ``d{name}/dt``).  A variable listed as another's derivative is a jet
    ///     of that unknown, not a new one.
    /// time_var : Expr
    ///     The independent variable.
    ///
    /// Raises
    /// ------
    /// DaeError
    ///     ``E-DAE-004`` when ``derivatives`` is longer than ``variables``, an
    ///     entry is not a symbol, a symbol is repeated, or ``time_var`` is
    ///     listed among the unknowns.
    ///
    /// Example::
    ///
    ///     # Pendulum in Cartesian coordinates (index 3); lam is algebraic:
    ///     #   x' = u, y' = w, u' = -lam*x, w' = -lam*y - 1, x**2 + y**2 = 1
    ///     dae = alkahest.DAE.new(
    ///         [dx - u, dy - w, du + lam * x, dw + lam * y + one, x**2 + y**2 - one],
    ///         [x, y, u, w, lam],
    ///         [dx, dy, du, dw],
    ///         t,
    ///     )
    #[staticmethod]
    fn new(
        py: Python<'_>,
        equations: Vec<PyRef<PyExpr>>,
        variables: Vec<PyRef<PyExpr>>,
        derivatives: Vec<PyRef<PyExpr>>,
        time_var: PyRef<PyExpr>,
    ) -> PyResult<PyDAE> {
        same_pool!("DAE"; equations, variables, derivatives, time_var);
        let pool_py = time_var.pool.clone_ref(py);
        let eq_ids: Vec<ExprId> = equations.iter().map(|e| e.id).collect();
        let var_ids: Vec<ExprId> = variables.iter().map(|e| e.id).collect();
        let deriv_ids: Vec<ExprId> = derivatives.iter().map(|e| e.id).collect();
        {
            // Pantelides, index reduction and Rosenfeld–Gröbner all walk the
            // equations recursively; refuse a too-deep one up front.
            let pool = pool_py.borrow(py);
            guard_depth_all(&pool.inner, &eq_ids)?;
            guard_depth_all(&pool.inner, &var_ids)?;
            guard_depth_all(&pool.inner, &deriv_ids)?;
            guard_depth(&pool.inner, time_var.id)?;
        }
        let dae = {
            let pool = pool_py.borrow(py);
            DAE::try_new(eq_ids, var_ids, deriv_ids, time_var.id, &pool.inner)
                .map_err(dae_error_to_py)?
        };
        Ok(PyDAE {
            inner: dae,
            pool: pool_py,
        })
    }

    /// Number of equations in the system.
    #[getter]
    fn n_equations(&self) -> usize {
        self.inner.n_equations()
    }

    /// Number of dependent variables in the system.
    #[getter]
    fn n_variables(&self) -> usize {
        self.inner.n_variables()
    }

    /// The independent (time) variable.
    #[getter]
    fn time_var(&self, py: Python<'_>) -> PyExpr {
        PyExpr {
            id: self.inner.time_var,
            pool: self.pool.clone_ref(py),
        }
    }

    /// Differentiation index, or ``None`` if it has not been computed.
    ///
    /// :func:`pantelides` sets it on the DAE it returns: ``0`` for an explicit
    /// ODE, ``1`` for a semi-explicit index-1 system, ``3`` for the Cartesian
    /// pendulum — the number of differentiations needed to determine every
    /// derivative, including one for the algebraic variables.
    #[getter]
    fn index(&self) -> Option<usize> {
        self.inner.index
    }

    /// The implicit equations, each meaning ``g = 0``.
    ///
    /// After :func:`pantelides` or :func:`rosenfeld_groebner` this is how you
    /// see which equations were added by differentiation.
    fn equations(&self, py: Python<'_>) -> Vec<PyExpr> {
        self.inner
            .equations
            .iter()
            .map(|&id| PyExpr {
                id,
                pool: self.pool.clone_ref(py),
            })
            .collect()
    }

    /// The dependent variables, parallel to :meth:`derivatives`.
    fn variables(&self, py: Python<'_>) -> Vec<PyExpr> {
        self.inner
            .variables
            .iter()
            .map(|&id| PyExpr {
                id,
                pool: self.pool.clone_ref(py),
            })
            .collect()
    }

    /// The derivative symbols: ``derivatives()[i]`` is ``d(variables()[i])/dt``.
    ///
    /// Index reduction appends higher jets here (``d2x/dt2``, …), so this is
    /// how the extra variables of a prolonged system get names.
    fn derivatives(&self, py: Python<'_>) -> Vec<PyExpr> {
        self.inner
            .derivatives
            .iter()
            .map(|&id| PyExpr {
                id,
                pool: self.pool.clone_ref(py),
            })
            .collect()
    }

    fn __repr__(&self, py: Python<'_>) -> String {
        let pool = self.pool.borrow(py);
        format!("DAE(\n{}\n)", self.inner.display(&pool.inner))
    }
}

/// `alkahest.pantelides(dae)` — structural index reduction of a DAE.
///
/// Matches equations to unknowns on their **highest** derivatives (Pryce's
/// Σ-method, equivalent to Pantelides' algorithm), differentiates each
/// equation as often as that matching requires, and returns the **reduced**
/// :class:`DAE` — the original equations followed by their derivatives — not a
/// report object.  Read them with :meth:`DAE.equations` and the new jets with
/// :meth:`DAE.derivatives`.
///
/// :attr:`DAE.index` on the result is the differentiation index: ``0`` for an
/// explicit ODE, ``1`` for a semi-explicit index-1 system, ``2`` for
/// ``x' = y, x = sin t``, ``3`` for the Cartesian pendulum.
///
/// Before returning, the Jacobian of the reduced system with respect to the
/// highest derivatives is checked to be non-singular at generic sample points
/// (exact rational arithmetic); a structural answer the coefficients
/// contradict is refused, never returned.
///
/// Raises
/// ------
/// DaeError
///     (a ``ValueError`` subclass) ``E-DAE-002`` when an equation would need
///     more than 10 differentiations — try :func:`dae_index_reduce`, which
///     falls back to :func:`rosenfeld_groebner`; ``E-DAE-003`` when there is
///     not one equation per unknown function or no matching exists;
///     ``E-DAE-004`` for a malformed DAE; ``E-DAE-005`` when the reduced
///     Jacobian is singular.
///
/// Example::
///
///     reduced = alkahest.pantelides(dae)
///     reduced.index            # 3 for the Cartesian pendulum
///     reduced.equations()      # original equations plus the differentiated ones
#[pyfunction]
#[pyo3(name = "pantelides")]
fn py_pantelides(py: Python<'_>, dae: PyRef<PyDAE>) -> PyResult<PyDAE> {
    let pool_py = dae.pool.clone_ref(py);
    let result = catch_internal_panic("pantelides", || {
        let pool = pool_py.borrow(py);
        core_pantelides_checked(&dae.inner, &pool.inner).map_err(dae_error_to_py)
    })?;
    Ok(PyDAE {
        inner: result.reduced_dae,
        pool: pool_py,
    })
}

/// Test hook for the panic boundary: panics inside `catch_internal_panic`.
///
/// Private (not exported from ``alkahest``); it exists so the test suite can
/// check that a panic reaches Python as ``AlkahestError`` ``E-INTERNAL-001``
/// rather than ``PanicException`` without depending on some input that still
/// happens to panic.
#[pyfunction]
#[pyo3(name = "_panic_boundary_selftest")]
fn py_panic_boundary_selftest() -> PyResult<()> {
    catch_internal_panic("_panic_boundary_selftest", || -> PyResult<()> {
        panic!("deliberate panic for the boundary self-test")
    })
}

// ---------------------------------------------------------------------------
// Phase 20: Hybrid ODE / Events
// ---------------------------------------------------------------------------

#[pyclass(name = "Event")]
struct PyEvent {
    inner: Event,
    /// The pool the guard and reset map were built in.
    pool: Py<PyExprPool>,
}

impl PoolBound for PyEvent {
    fn for_each_pool(&self, f: &mut dyn FnMut(*mut pyo3::ffi::PyObject)) {
        self.pool.for_each_pool(f)
    }
}

impl PoolBound for PyComponent {
    fn for_each_pool(&self, f: &mut dyn FnMut(*mut pyo3::ffi::PyObject)) {
        self.pool.for_each_pool(f)
    }
}

impl PoolBound for PyPort {
    fn for_each_pool(&self, f: &mut dyn FnMut(*mut pyo3::ffi::PyObject)) {
        self.pool.for_each_pool(f)
    }
}

#[pymethods]
impl PyEvent {
    #[staticmethod]
    fn new(
        py: Python<'_>,
        name: &str,
        condition: PyRef<PyExpr>,
        reset_map: Vec<(PyRef<PyExpr>, PyRef<PyExpr>)>,
    ) -> PyResult<PyEvent> {
        same_pool!("Event"; condition, reset_map);
        let reset: Vec<(ExprId, ExprId)> = reset_map.iter().map(|(v, e)| (v.id, e.id)).collect();
        Ok(PyEvent {
            inner: Event::new(name, condition.id, reset),
            pool: condition.pool.clone_ref(py),
        })
    }

    fn rising(mut slf: PyRefMut<'_, Self>) {
        slf.inner.direction = 1;
    }

    fn falling(mut slf: PyRefMut<'_, Self>) {
        slf.inner.direction = -1;
    }

    fn __repr__(&self) -> String {
        format!(
            "Event(name='{}', direction={})",
            self.inner.name, self.inner.direction
        )
    }
}

/// Ordinary differential equation system with discrete events.
///
/// A :class:`HybridODE` wraps a continuous :class:`ODE` and a list of
/// :class:`Event` objects.  Each event specifies a guard condition and a
/// reset map that is applied when the guard crosses zero.
///
/// Construction::
///
///     hybrid = alkahest.HybridODE.new(ode)
///     hybrid = hybrid.add_event(event)
///
/// Attributes
/// ----------
/// n_events : int
///     Number of discrete events attached to this system.
#[pyclass(name = "HybridODE")]
struct PyHybridODE {
    inner: HybridODE,
    pool: Py<PyExprPool>,
}

#[pymethods]
impl PyHybridODE {
    #[staticmethod]
    fn new(py: Python<'_>, ode: PyRef<PyODE>) -> PyHybridODE {
        let pool_py = ode.pool.clone_ref(py);
        PyHybridODE {
            inner: HybridODE::new(ode.inner.clone()),
            pool: pool_py,
        }
    }

    fn add_event(&self, py: Python<'_>, event: PyRef<PyEvent>) -> PyResult<PyHybridODE> {
        same_pool!("HybridODE.add_event"; self.pool, event);
        let new_inner = self.inner.clone().add_event(event.inner.clone());
        Ok(PyHybridODE {
            inner: new_inner,
            pool: self.pool.clone_ref(py),
        })
    }

    /// Number of registered discrete events.
    #[getter]
    fn n_events(&self) -> usize {
        self.inner.events.len()
    }

    fn guards(&self, py: Python<'_>) -> Vec<PyExpr> {
        self.inner
            .guards()
            .into_iter()
            .map(|id| PyExpr {
                id,
                pool: self.pool.clone_ref(py),
            })
            .collect()
    }

    fn __repr__(&self, py: Python<'_>) -> String {
        let pool = self.pool.borrow(py);
        self.inner.display(&pool.inner)
    }
}

// ---------------------------------------------------------------------------
// Phase 18: Acausal components
// ---------------------------------------------------------------------------

#[pyclass(from_py_object, name = "Port")]
struct PyPort {
    inner: Port,
    pool: Py<PyExprPool>,
}

impl Clone for PyPort {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            pool: clone_py(&self.pool),
        }
    }
}

#[pymethods]
impl PyPort {
    #[getter]
    fn potential(&self, py: Python<'_>) -> PyExpr {
        PyExpr {
            id: self.inner.potential,
            pool: self.pool.clone_ref(py),
        }
    }

    #[getter]
    fn flow(&self, py: Python<'_>) -> PyExpr {
        PyExpr {
            id: self.inner.flow,
            pool: self.pool.clone_ref(py),
        }
    }

    #[getter]
    fn name(&self) -> &str {
        &self.inner.name
    }
}

/// A physical component (resistor, capacitor, voltage source, …) with named
/// :class:`Port` connectors and internal constitutive equations.
///
/// Construct components via :func:`resistor`, :func:`capacitor`, or
/// :func:`voltage_source`, then register them on an :class:`AcausalSystem`
/// with :meth:`AcausalSystem.add_component` and wire them together with
/// :meth:`AcausalSystem.connect`.
#[pyclass(from_py_object, name = "Component")]
struct PyComponent {
    inner: Component,
    pool: Py<PyExprPool>,
}

impl Clone for PyComponent {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            pool: clone_py(&self.pool),
        }
    }
}

#[pymethods]
impl PyComponent {
    #[getter]
    fn name(&self) -> &str {
        &self.inner.name
    }

    /// Number of constitutive equations contributed by this component.
    #[getter]
    fn n_equations(&self) -> usize {
        self.inner.equations.len()
    }

    /// Number of external connection ports.
    #[getter]
    fn n_ports(&self) -> usize {
        self.inner.ports.len()
    }

    /// All ports, in declaration order.
    fn ports(&self, py: Python<'_>) -> Vec<PyPort> {
        self.inner
            .ports
            .iter()
            .map(|p| PyPort {
                inner: p.clone(),
                pool: self.pool.clone_ref(py),
            })
            .collect()
    }

    /// Look up a port by its full name (e.g. `"R1.p"`), or `None` if absent.
    fn port(&self, py: Python<'_>, name: &str) -> Option<PyPort> {
        self.inner.port(name).map(|p| PyPort {
            inner: p.clone(),
            pool: self.pool.clone_ref(py),
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "Component(name={:?}, n_ports={}, n_equations={})",
            self.inner.name,
            self.inner.ports.len(),
            self.inner.equations.len()
        )
    }
}

/// Acausal component-based modelling system.
///
/// An :class:`AcausalSystem` aggregates components connected through
/// :class:`Port` objects (potential/flow pairs).  Add components with
/// :meth:`add_component`, wire ports together with :meth:`connect`, and
/// call :meth:`flatten` to convert the component network into an equivalent
/// :class:`DAE` suitable for simulation or index reduction.
///
/// Example (RC circuit)::
///
///     p = alkahest.ExprPool()
///     t = p.symbol("t")
///
///     src = alkahest.voltage_source("V1", p.symbol("Vs"))
///     res = alkahest.resistor("R1", p.symbol("R"))
///     cap = alkahest.capacitor("C1", p.symbol("C"))
///     gnd = alkahest.ground("G", p)
///
///     sys = alkahest.AcausalSystem(p)
///     for c in (src, res, cap, gnd):
///         sys.add_component(c["component"])
///
///     sys.connect(src["component"].port("V1.p"), res["component"].port("R1.p"))
///     sys.connect(res["component"].port("R1.n"), cap["component"].port("C1.p"))
///     sys.connect(cap["component"].port("C1.n"), src["component"].port("V1.n"))
///     sys.connect(src["component"].port("V1.n"), gnd["component"].port("G.p"))
///
///     dae = sys.flatten(t)   # 15 equations in 15 unknowns
#[pyclass(name = "AcausalSystem")]
struct PyAcausalSystem {
    inner: AcausalSystem,
    pool: Py<PyExprPool>,
}

#[pymethods]
impl PyAcausalSystem {
    #[new]
    fn new(_py: Python<'_>, pool: PyRef<PyExprPool>) -> PyAcausalSystem {
        let pool_py: Py<PyExprPool> = pool.into();
        PyAcausalSystem {
            inner: AcausalSystem::new(),
            pool: pool_py,
        }
    }

    /// Add a component (e.g. from :func:`resistor`, :func:`capacitor`,
    /// :func:`voltage_source`) to the system.
    fn add_component(&mut self, component: PyRef<PyComponent>) -> PyResult<()> {
        same_pool!("AcausalSystem.add_component"; self.pool, component);
        self.inner.add_component(component.inner.clone());
        Ok(())
    }

    /// Connect two ports, putting them in the same node.  Connections are
    /// transitive: every node of `k` ports gets `k - 1` potential equalities
    /// and one Kirchhoff flow sum `Σ flow == 0` when flattened.
    fn connect(&mut self, port_a: PyRef<PyPort>, port_b: PyRef<PyPort>) -> PyResult<()> {
        same_pool!("AcausalSystem.connect"; self.pool, port_a, port_b);
        self.inner.connect(&port_a.inner, &port_b.inner);
        Ok(())
    }

    /// Flatten all component and node equations into a :class:`DAE`.
    ///
    /// A port of a component that is connected to nothing gets `flow == 0`.
    fn flatten(&self, py: Python<'_>, time_var: PyRef<PyExpr>) -> PyResult<PyDAE> {
        same_pool!("AcausalSystem.flatten"; self.pool, time_var);
        let pool = self.pool.borrow(py);
        let dae = self.inner.flatten(time_var.id, &pool.inner);
        drop(pool);
        Ok(PyDAE {
            inner: dae,
            pool: self.pool.clone_ref(py),
        })
    }
}

/// Pack a core `Component` into the dict shape returned by `resistor`,
/// `capacitor`, and `voltage_source`: `{"name", "n_equations", "n_ports",
/// "component"}`, where `"component"` is a :class:`Component` instance that
/// can be passed to `AcausalSystem.add_component` and `.port(name)`.
fn component_to_pydict(
    py: Python<'_>,
    comp: Component,
    pool: Py<PyExprPool>,
) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item("name", comp.name.clone())?;
    d.set_item("n_equations", comp.equations.len())?;
    d.set_item("n_ports", comp.ports.len())?;
    d.set_item(
        "component",
        PyComponent { inner: comp, pool }.into_py_any(py)?,
    )?;
    d.into_py_any(py)
}

/// `alkahest.resistor(name, resistance)` — create a resistor component.
///
/// Returns a dict `{"name", "n_equations", "n_ports", "component"}`; the
/// `"component"` entry is a :class:`Component` usable with
/// `AcausalSystem.add_component` and `.port(name)`.
#[pyfunction]
#[pyo3(name = "resistor")]
fn py_resistor(py: Python<'_>, name: &str, resistance: PyRef<PyExpr>) -> PyResult<Py<PyAny>> {
    let pool_py = resistance.pool.clone_ref(py);
    let pool = resistance.pool.borrow(py);
    let comp = core_resistor(name, resistance.id, &pool.inner);
    drop(pool);
    component_to_pydict(py, comp, pool_py)
}

/// `alkahest.capacitor(name, capacitance)` — create an ideal capacitor
/// component (`C * dv/dt = i`).
///
/// Returns a dict `{"name", "n_equations", "n_ports", "component"}`; the
/// `"component"` entry is a :class:`Component` usable with
/// `AcausalSystem.add_component` and `.port(name)`.
#[pyfunction]
#[pyo3(name = "capacitor")]
fn py_capacitor(py: Python<'_>, name: &str, capacitance: PyRef<PyExpr>) -> PyResult<Py<PyAny>> {
    let pool_py = capacitance.pool.clone_ref(py);
    let pool = capacitance.pool.borrow(py);
    let comp = core_capacitor(name, capacitance.id, &pool.inner);
    drop(pool);
    component_to_pydict(py, comp, pool_py)
}

/// `alkahest.voltage_source(name, voltage)` — create an ideal voltage
/// source component (`v_p - v_n = V`).
///
/// Returns a dict `{"name", "n_equations", "n_ports", "component"}`; the
/// `"component"` entry is a :class:`Component` usable with
/// `AcausalSystem.add_component` and `.port(name)`.
#[pyfunction]
#[pyo3(name = "voltage_source")]
fn py_voltage_source(py: Python<'_>, name: &str, voltage: PyRef<PyExpr>) -> PyResult<Py<PyAny>> {
    let pool_py = voltage.pool.clone_ref(py);
    let pool = voltage.pool.borrow(py);
    let comp = core_voltage_source(name, voltage.id, &pool.inner);
    drop(pool);
    component_to_pydict(py, comp, pool_py)
}

/// `alkahest.ground(name, pool)` — create a ground (reference) component:
/// one port `"{name}.p"` with potential `0` and an unconstrained flow.
///
/// Connect it to one node of a circuit: the potentials are otherwise fixed
/// only up to a common constant, and the flattened DAE is singular.
///
/// Returns a dict `{"name", "n_equations", "n_ports", "component"}` like
/// :func:`resistor`.
#[pyfunction]
#[pyo3(name = "ground")]
fn py_ground(py: Python<'_>, name: &str, pool: Py<PyExprPool>) -> PyResult<Py<PyAny>> {
    let comp = core_ground(name, &pool.borrow(py).inner);
    component_to_pydict(py, comp, pool)
}

// ---------------------------------------------------------------------------
// Phase 21 — JIT compiled evaluation
// ---------------------------------------------------------------------------

/// A compile failure as a Python exception.
///
/// An expression with a free symbol the input list does not bind is refused
/// with `E-JIT-005`, carried out of band because `JitError` is an exhaustive
/// public enum; recover it so it raises `JitError` with its own code instead
/// of the `NaN`-everywhere function it used to produce. Any other failure
/// keeps the `RuntimeError` it has always raised.
fn jit_compile_error_to_py(e: alkahest_core::JitError) -> PyErr {
    if let Some(refusal) = alkahest_core::take_unbound_symbols() {
        return Python::attach(|py| {
            let exc_type = py.get_type::<PyJitError>();
            make_structured_err(py, &exc_type, &refusal)
        });
    }
    if let Some(refusal) = alkahest_core::take_unevaluable_functions() {
        return Python::attach(|py| {
            let exc_type = py.get_type::<PyJitError>();
            make_structured_err(py, &exc_type, &refusal)
        });
    }
    pyo3::exceptions::PyRuntimeError::new_err(e.to_string())
}

/// Compile a symbolic expression to a fast native function.
///
/// Returns a callable Python object (PyCompiledFn).
///
/// `expected_evals`, when given, is the number of evaluations the caller plans
/// (e.g. the length of the arrays it will pass to `numpy_eval`); it lets a
/// small expression that would otherwise get the interpreter be compiled
/// natively up front. Without it, the first large batch call upgrades the
/// function on its own (see `PyCompiledFn::batch_fn`).
///
/// Given a list (or tuple) of expressions instead of one, returns a
/// `CompiledVecFn` evaluating all of them in one pass per point, with the
/// subexpressions they share computed once — the shape of a gradient or a
/// Jacobian. `numpy_eval` on it returns an array with one row per output.
///
/// `optimize` controls the polynomial pass: sums that are polynomials (in the
/// inputs and in any non-polynomial subexpression) are rewritten into
/// multivariate Horner schemes before lowering, when that clearly saves
/// operations; then operand pairs that recur in several sums or products
/// (also across the outputs of a list) are computed once and shared
/// (common-pair elimination). A rewritten sum rounds differently from the
/// expanded form, so results can differ from `eval_expr` in the last few
/// bits. `None` (the default) means on, unless the environment variable
/// `ALKAHEST_JIT_HORNER` is `0` (both passes off) or `ALKAHEST_JIT_CPE` is
/// `0` (pair elimination off); `False` compiles every expression exactly as
/// written.
#[pyfunction]
#[pyo3(
    name = "compile_expr",
    signature = (expr, inputs, expected_evals = None, *, optimize = None)
)]
fn py_compile_expr(
    py: Python<'_>,
    expr: &Bound<'_, PyAny>,
    inputs: &Bound<'_, PyList>,
    expected_evals: Option<u64>,
    optimize: Option<bool>,
) -> PyResult<Py<PyAny>> {
    let mut options = alkahest_core::CodegenOptions::default();
    if let Some(on) = optimize {
        options = options.with_horner(on).with_cpe(on);
    }
    if expr.is_instance_of::<PyList>() || expr.is_instance_of::<PyTuple>() {
        return py_compile_many(py, expr, inputs, options).map(|f| f.to_py_any(py));
    }
    let expr: PyRef<PyExpr> = expr.extract()?;
    py_compile_one(py, expr, inputs, expected_evals, options).map(|f| f.to_py_any(py))
}

fn warn_no_native_jit(py: Python<'_>) -> PyResult<()> {
    if !core_jit_available() {
        let warnings = py.import("warnings")?;
        warnings.call_method1(
            "warn",
            (
                "Native JIT compilation (Cranelift or LLVM) is not available in this build; \
                 compile_expr() is using the interpreter. For native performance install a \
                 wheel built with the `cranelift` feature (no system dependencies) or \
                 rebuild with maturin develop --manifest-path alkahest-py/Cargo.toml \
                 --features cranelift (or `jit` for LLVM 21).",
                py.get_type::<pyo3::exceptions::PyRuntimeWarning>(),
                // stack level 2 so the warning points at the caller's site
                2i32,
            ),
        )?;
    }
    Ok(())
}

/// `compile_expr([e1, e2, …], inputs)`.
fn py_compile_many(
    py: Python<'_>,
    exprs: &Bound<'_, PyAny>,
    inputs: &Bound<'_, PyList>,
    options: alkahest_core::CodegenOptions,
) -> PyResult<PyCompiledVecFn> {
    let items: Vec<Bound<'_, PyAny>> = exprs.try_iter()?.collect::<PyResult<_>>()?;
    let Some(first) = items.first() else {
        return Err(PyValueError::new_err(
            "compile_expr() was given an empty list of expressions; pass at least one",
        ));
    };
    let first: PyRef<PyExpr> = first.extract()?;
    let pool_obj = first.pool.clone_ref(py);
    drop(first);
    warn_no_native_jit(py)?;
    let out_ids: Vec<ExprId> = items
        .iter()
        .map(|item| Ok(extract_expr_in(item, &pool_obj, "compile_expr", "an output")?.id))
        .collect::<PyResult<_>>()?;
    let input_ids: Vec<ExprId> = inputs
        .iter()
        .map(|item| Ok(extract_expr_in(&item, &pool_obj, "compile_expr", "an input")?.id))
        .collect::<PyResult<_>>()?;
    let pool = pool_obj.borrow(py);
    guard_depth_all(&pool.inner, &out_ids)?;
    let compiled = alkahest_core::compile_many_with_options(
        &out_ids,
        &input_ids,
        &pool.inner,
        alkahest_core::CompileConfig::default(),
        options,
    )
    .map_err(jit_compile_error_to_py)?;
    Ok(PyCompiledVecFn {
        inner: Arc::new(compiled),
    })
}

fn py_compile_one(
    py: Python<'_>,
    expr: PyRef<PyExpr>,
    inputs: &Bound<'_, PyList>,
    expected_evals: Option<u64>,
    options: alkahest_core::CodegenOptions,
) -> PyResult<PyCompiledFn> {
    warn_no_native_jit(py)?;

    let pool = expr.pool.borrow(py);
    guard_depth(&pool.inner, expr.id)?;
    let input_ids: Vec<ExprId> = inputs
        .iter()
        .map(|item| {
            let e = extract_expr_in(&item, &expr.pool, "compile_expr", "an input")?;
            Ok(e.id)
        })
        .collect::<PyResult<_>>()?;
    drop(pool);

    let pool_ref = expr.pool.borrow(py);
    let config = expected_evals
        .map(alkahest_core::CompileConfig::for_batch)
        .unwrap_or_default();
    let compiled =
        alkahest_core::compile_with_options(expr.id, &input_ids, &pool_ref.inner, config, options)
            .map_err(jit_compile_error_to_py)?;
    drop(pool_ref);

    Ok(PyCompiledFn::with_source(
        Arc::new(compiled),
        expr.pool.clone_ref(py),
        expr.id,
        input_ids,
        options,
    ))
}

/// Return True if any native JIT backend is available in this build.
///
/// When False, `compile_expr` falls back to the tree-walking interpreter and
/// emits a RuntimeWarning.
#[pyfunction]
#[pyo3(name = "jit_is_available")]
fn py_jit_is_available() -> bool {
    core_jit_available()
}

/// Return the Cargo feature flags compiled into this extension.
///
/// This reports the installed artifact, not the project defaults or the
/// availability of Python fallback functions.
///
/// # Every key must name something a caller can reach
///
/// A capability bit exists so an agent can decide what to use without probing.
/// That makes an unreachable `true` the same class of defect as a silent wrong
/// answer, and a bit that correlates with nothing at all only marginally
/// better. Two keys were dropped in 3.8 for failing that test, and
/// `tests/test_agent_contract.py::test_every_advertised_feature_has_an_entry_point`
/// now walks this map and refuses any key without a named entry point:
///
/// - `groebner_cuda` reported `--features groebner-cuda`, but the GPU Gröbner
///   kernel has no PyO3 binding at all — `GroebnerBasis` exposes only CPU
///   methods and `compute_groebner_basis_gpu` is reachable from Rust only. No
///   Python observation could distinguish `true` from `false`.
/// - `numpy` reported a Cargo feature that gated the `numpy` crate, which
///   this crate never used. `alkahest.numpy_eval` works through the buffer
///   protocol regardless, so the bit was `false` on every build that shipped
///   and predicted nothing about NumPy support either way.
#[pyfunction]
#[pyo3(name = "_build_features")]
fn py_build_features() -> std::collections::HashMap<String, bool> {
    [
        ("egraph", cfg!(feature = "egraph")),
        ("groebner", cfg!(feature = "groebner")),
        // Retain the Cargo feature names for compatibility and expose
        // backend-specific names so callers need not infer what `jit` means.
        // `cuda` implies `alkahest-core/jit` (see alkahest-core's Cargo.toml:
        // `cuda = ["jit", "dep:cudarc"]`), so a build with `--features cuda`
        // links the LLVM backend even though *this* crate's own `jit` feature
        // is off. Reporting `cfg!(feature = "jit")` alone therefore said
        // `llvm_jit: false` on a build that demonstrably emits NVPTX — the
        // capability contract has to describe what is linked, not which flag
        // the caller happened to name.
        ("jit", cfg!(feature = "jit") || cfg!(feature = "cuda")),
        ("cranelift", cfg!(feature = "cranelift")),
        ("llvm_jit", cfg!(feature = "jit") || cfg!(feature = "cuda")),
        ("cranelift_jit", cfg!(feature = "cranelift")),
        ("parallel", cfg!(feature = "parallel")),
        // `cuda` stays: it is falsifiable. `true` guarantees `ak.compile_cuda`
        // and `ak.CudaCompiledFn` exist, `false` guarantees they do not.
        ("cuda", cfg!(feature = "cuda")),
        // The two theta bits are not Cargo features — `build.rs` probes
        // libflint's symbol table, because FLINT absorbed Arb in 3.0 and
        // rewrote the acb_theta API in 3.2. Both are falsifiable in the sense
        // this contract requires: `false` guarantees every entry point behind
        // them refuses with `E-THETA-001` rather than computing, so a caller
        // can distinguish the two states by observation. They are reported
        // here because the alternative is a suite that passes without
        // executing any theta, which is what a stock-apt FLINT produces.
        (
            "arb_backend",
            alkahest_core::experimental::arb_backend_available(),
        ),
        (
            "riemann_theta",
            alkahest_core::experimental::riemann_theta_available(),
        ),
    ]
    .into_iter()
    .map(|(name, enabled)| (name.to_string(), enabled))
    .collect()
}

/// `E-EVAL-005` when `expr` mentions an undefined function `f(…)` or a
/// derivative of one: it has no numeric value, and saying so with a code is
/// better than the generic "could not be evaluated".
fn refuse_undefined_function(py: Python<'_>, expr: ExprId, pool: &ExprPool) -> PyResult<()> {
    if alkahest_core::diff::undefined::has_undefined_function(expr, pool) {
        return Err(domain_error(
            py,
            "E-EVAL-005",
            "expression contains an undefined function or a derivative of one, which has \
             no numeric value"
                .to_string(),
            "substitute a definition first: subs(expr, {f(t): body}) or \
             replace_function(expr, f(x), body), or functions_to_symbols(...) and bind the symbols",
        ));
    }
    Ok(())
}

/// Evaluate a symbolic expression numerically using the interpreter.
///
/// `bindings` is a dict mapping Expr → float.
#[pyfunction]
#[pyo3(name = "eval_expr")]
fn py_eval_expr(
    py: Python<'_>,
    expr: &Bound<'_, PyAny>,
    bindings: &Bound<'_, PyDict>,
) -> PyResult<f64> {
    let (expr_id, pool_py) = if let Ok(dr) = expr.cast::<PyDerivedResult>() {
        let dr = dr.borrow();
        (dr.value.id, dr.value.pool.clone_ref(py))
    } else {
        let e: PyRef<PyExpr> = expr.extract()?;
        (e.id, e.pool.clone_ref(py))
    };
    let pool = pool_py.borrow(py);
    guard_depth(&pool.inner, expr_id)?;
    refuse_undefined_function(py, expr_id, &pool.inner)?;
    let mut env = std::collections::HashMap::new();
    for (key, value) in bindings.iter() {
        let var = extract_expr_in(&key, &pool_py, "eval_expr", "a binding key")?;
        let val: f64 = value.extract()?;
        env.insert(var.id, val);
    }
    core_eval_interp_real(expr_id, &env, &pool.inner).map_err(|e| match e {
        alkahest_core::InterpEvalError::Unevaluable => pyo3::exceptions::PyValueError::new_err(
            "expression could not be evaluated (unbound variable or unsupported node)",
        ),
        alkahest_core::InterpEvalError::NonFinite => domain_error(
            py,
            "E-EVAL-009",
            "expression is undefined at this point: substituting the bindings produced a \
             non-finite result (e.g. division by zero) or a value that is not a real number \
             (e.g. log(-1); a real value reached through complex intermediates is returned). \
             This is not the same as a removable- \
             singularity limit — if you want the limiting value, call cancel() first and \
             evaluate the simplified expression."
                .to_string(),
            "result is not finite",
        ),
    })
}

#[pyclass(name = "CompiledFn", unsendable)]
struct PyCompiledFn {
    /// Shared ownership — multiple `PyCompiledFn` objects from a `CompileCache`
    /// reference the same compiled code without recompilation.
    inner: Arc<alkahest_core::CompiledFn>,
    /// What `inner` was compiled from, kept so a large batch can recompile
    /// it natively (see [`PyCompiledFn::batch_fn`]).
    source: Option<CompiledFnSource>,
    /// The natively compiled function for large batches, once built — or
    /// `inner` again if the upgrade could not produce a native one, so it is
    /// attempted only once.
    batch: std::cell::RefCell<Option<Arc<alkahest_core::CompiledFn>>>,
}

struct CompiledFnSource {
    pool: Py<PyExprPool>,
    expr: ExprId,
    inputs: Vec<ExprId>,
    options: alkahest_core::CodegenOptions,
}

/// Smallest batch for which an interpreter-tier function is recompiled
/// natively before evaluating. Cranelift takes ~0.5 ms to compile a small
/// expression that the interpreter evaluates in ~0.1 µs per point, so the
/// recompilation pays for itself only a few thousand points in.
const BATCH_JIT_MIN_POINTS: usize = 4096;

impl PyCompiledFn {
    fn with_source(
        inner: Arc<alkahest_core::CompiledFn>,
        pool: Py<PyExprPool>,
        expr: ExprId,
        inputs: Vec<ExprId>,
        options: alkahest_core::CodegenOptions,
    ) -> Self {
        PyCompiledFn {
            inner,
            source: Some(CompiledFnSource {
                pool,
                expr,
                inputs,
                options,
            }),
            batch: std::cell::RefCell::new(None),
        }
    }

    /// The function a batch of `n_points` should run on.
    ///
    /// `compile_expr` has no idea how many points it will be asked for, so a
    /// small expression gets the interpreter even when a native backend is
    /// compiled in. The batch entry points *do* know, and for a large batch the
    /// native code wins by an order of magnitude or more — so the first such
    /// call recompiles with that hint and caches the result on this object.
    /// Both tiers compute the same values (the backends' agreement tests are
    /// bit-exact), except in a polynomial sum the native tier's Horner pass
    /// rewrote, which can differ in the last few bits (`optimize=False`
    /// keeps the two identical).
    fn batch_fn(&self, py: Python<'_>, n_points: usize) -> Arc<alkahest_core::CompiledFn> {
        if let Some(f) = self.batch.borrow().as_ref() {
            return f.clone();
        }
        if n_points < BATCH_JIT_MIN_POINTS
            || self.inner.compile_tier() != alkahest_core::CompileTier::Interpreter
        {
            return self.inner.clone();
        }
        // A large batch settles which backend batches run on. With no native
        // backend compiled in (or no source to recompile from) the answer is
        // the interpreter, and it is recorded like any other so `_batch_tier`
        // says "interpreter" rather than `None`, which reads as "no large
        // batch seen yet".
        let Some(src) = self.source.as_ref().filter(|_| core_jit_available()) else {
            *self.batch.borrow_mut() = Some(self.inner.clone());
            return self.inner.clone();
        };
        let upgraded = {
            let Ok(pool) = src.pool.try_borrow(py) else {
                return self.inner.clone();
            };
            alkahest_core::compile_with_options(
                src.expr,
                &src.inputs,
                &pool.inner,
                alkahest_core::CompileConfig::for_batch(n_points as u64),
                src.options,
            )
        };
        let f = upgraded
            .map(Arc::new)
            .unwrap_or_else(|_| self.inner.clone());
        *self.batch.borrow_mut() = Some(f.clone());
        f
    }
}

/// Several outputs compiled together: `compile_expr([e1, e2, …], inputs)`.
///
/// Calling it on one point returns a list with one value per output;
/// `numpy_eval(f, xs, ys)` returns an array of shape `(n_outputs, *xs.shape)`.
/// Subexpressions the outputs share are evaluated once per point, and every
/// output equals what `compile_expr` of that expression alone returns on the
/// same tier (a polynomial sum rewritten by the native tier's Horner pass is
/// not rewritten on the interpreter tier; see `compile_expr(optimize=...)`).
#[pyclass(name = "CompiledVecFn", unsendable)]
struct PyCompiledVecFn {
    inner: Arc<alkahest_core::CompiledVecFn>,
}

#[pymethods]
impl PyCompiledVecFn {
    /// Evaluate every output at one point, given as a single sequence of
    /// floats (one per input variable). Returns a list of `n_outputs` floats.
    fn __call__(&self, point: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
        let n = self.inner.n_inputs();
        let inputs: Vec<f64> = point.extract().map_err(|_| {
            PyTypeError::new_err(format!(
                "CompiledVecFn takes the {n} input value(s) as a single sequence, e.g. \
                 f([1.0, 2.0]); got {}. To evaluate over arrays use alkahest.numpy_eval(f, xs, ys).",
                py_type_name(point)
            ))
        })?;
        if inputs.len() != n {
            return Err(PyValueError::new_err(format!(
                "expected {n} inputs, got {}",
                inputs.len()
            )));
        }
        let mut out = vec![0.0; self.inner.n_outputs()];
        self.inner.call(&inputs, &mut out);
        Ok(out)
    }

    #[getter]
    fn n_inputs(&self) -> usize {
        self.inner.n_inputs()
    }

    #[getter]
    fn n_outputs(&self) -> usize {
        self.inner.n_outputs()
    }

    /// Backend evaluating the outputs: ``"interpreter"``, ``"cranelift"`` or
    /// ``"llvm"``.
    #[getter]
    fn tier(&self) -> &'static str {
        compile_tier_name(self.inner.compile_tier())
    }

    fn __repr__(&self) -> String {
        format!(
            "<CompiledVecFn n_inputs={} n_outputs={} tier={}>",
            self.inner.n_inputs(),
            self.inner.n_outputs(),
            compile_tier_name(self.inner.compile_tier())
        )
    }

    /// Zero-copy batch evaluation (internal: used by `numpy_eval`).
    /// `output` is a writable C-contiguous float64 array of shape
    /// `(n_outputs, n_points)`.
    #[pyo3(signature = (inputs, output, parallel = false))]
    fn _call_batch_arrays(
        &self,
        py: Python<'_>,
        inputs: &Bound<'_, PyList>,
        output: &Bound<'_, PyAny>,
        parallel: bool,
    ) -> PyResult<()> {
        let n_out = self.inner.n_outputs();
        let out = array_view(output, true, "output")?;
        if out.shape.len() != 2 || out.shape[0] != n_out {
            return Err(PyValueError::new_err(format!(
                "output must have shape ({n_out}, n_points), got {:?}",
                out.shape
            )));
        }
        let n = out.shape[1];
        if inputs.len() != self.inner.n_inputs() {
            return Err(PyValueError::new_err(format!(
                "expected {} input array(s), got {}",
                self.inner.n_inputs(),
                inputs.len()
            )));
        }
        let views: Vec<ArrayView> = inputs
            .iter()
            .map(|a| array_view(&a, false, "each input"))
            .collect::<PyResult<_>>()?;
        if let Some(v) = views.iter().find(|v| v.len() != n) {
            return Err(PyValueError::new_err(format!(
                "all input arrays must have {n} elements, got {}",
                v.len()
            )));
        }
        if n == 0 || n_out == 0 {
            return Ok(());
        }
        let bytes = n * std::mem::size_of::<f64>();
        let out_range = out.addr..out.addr + n_out * bytes;
        let mut owned = Vec::new();
        // SAFETY: as in `PyCompiledFn::_call_batch_arrays`; the output rows
        // are disjoint `n`-element slices of one validated array.
        let cols = unsafe { batch_columns(&views, n, out_range, &mut owned) };
        let mut rows: Vec<&mut [f64]> = (0..n_out)
            .map(|k| unsafe {
                std::slice::from_raw_parts_mut((out.addr + k * bytes) as *mut f64, n)
            })
            .collect();
        let f = self.inner.clone();
        py.detach(|| {
            #[cfg(feature = "parallel")]
            if parallel {
                return f.call_batch_par(&cols, &mut rows);
            }
            let _ = parallel;
            f.call_batch(&cols, &mut rows)
        });
        Ok(())
    }
}

fn compile_tier_name(tier: alkahest_core::CompileTier) -> &'static str {
    match tier {
        alkahest_core::CompileTier::Interpreter => "interpreter",
        #[cfg(feature = "cranelift")]
        alkahest_core::CompileTier::Cranelift => "cranelift",
        #[cfg(feature = "jit")]
        alkahest_core::CompileTier::Llvm => "llvm",
        #[allow(unreachable_patterns)]
        _ => "native",
    }
}

/// A C-contiguous native-endian `float64` array, seen through its
/// `__array_interface__`: the address of its first element and its shape.
///
/// This is how `numpy_eval` hands arrays to the compiled code without
/// copying them. It needs only attribute access, so it works on every build —
/// including the limited-API (abi3) builds for Python < 3.11, where PyO3's
/// buffer protocol does not exist and the batch path used to fall back to
/// `.tolist()`, boxing one Python `float` per element.
struct ArrayView {
    addr: usize,
    shape: Vec<usize>,
}

impl ArrayView {
    fn len(&self) -> usize {
        self.shape.iter().product()
    }
}

fn array_view(obj: &Bound<'_, PyAny>, writable: bool, what: &str) -> PyResult<ArrayView> {
    let bad = |why: &str| {
        PyTypeError::new_err(format!(
            "{what} must be a C-contiguous float64 NumPy array ({why})"
        ))
    };
    let iface = obj
        .getattr("__array_interface__")
        .map_err(|_| bad("it has no __array_interface__"))?;
    let d = iface
        .cast::<PyDict>()
        .map_err(|_| bad("__array_interface__ is not a dict"))?;
    let get = |key: &str| d.get_item(key).ok().flatten();
    let typestr: String = get("typestr")
        .and_then(|t| t.extract().ok())
        .ok_or_else(|| bad("no typestr"))?;
    let native = if cfg!(target_endian = "little") {
        "<f8"
    } else {
        ">f8"
    };
    if typestr != native {
        return Err(bad(&format!("dtype {typestr}")));
    }
    if get("mask").is_some_and(|m| !m.is_none()) {
        return Err(bad("masked arrays are not supported"));
    }
    let shape: Vec<usize> = get("shape")
        .and_then(|t| t.extract().ok())
        .ok_or_else(|| bad("no shape"))?;
    if let Some(strides) = get("strides").filter(|s| !s.is_none()) {
        let strides: Vec<isize> = strides.extract().map_err(|_| bad("unreadable strides"))?;
        // C order: the last axis has stride 8, each earlier one the product
        // of the later extents. Axes of extent 1 may carry any stride.
        let mut expect = std::mem::size_of::<f64>() as isize;
        for (&n, &st) in shape.iter().zip(&strides).rev() {
            if n > 1 && st != expect {
                return Err(bad("not C-contiguous"));
            }
            expect = expect.saturating_mul(n as isize);
        }
    }
    let (addr, readonly): (usize, bool) = get("data")
        .and_then(|t| t.extract().ok())
        .ok_or_else(|| bad("no data pointer"))?;
    if writable && readonly {
        return Err(PyValueError::new_err(format!("{what} is read-only")));
    }
    if addr % std::mem::align_of::<f64>() != 0 {
        return Err(bad("misaligned data"));
    }
    Ok(ArrayView { addr, shape })
}

/// Input columns for a batch, read in place — except a column that overlaps
/// the output memory, which is copied first so the evaluation never reads a
/// value it has already overwritten (`numpy_eval` into one of its own
/// inputs).
///
/// # Safety
///
/// Each view must describe a live array of `n` elements, kept alive (and not
/// resized) by the caller for as long as the returned slices are used.
unsafe fn batch_columns(
    views: &[ArrayView],
    n: usize,
    out: std::ops::Range<usize>,
    owned: &mut Vec<Vec<f64>>,
) -> Vec<&'static [f64]> {
    let bytes = n * std::mem::size_of::<f64>();
    let mut cols: Vec<&'static [f64]> = Vec::with_capacity(views.len());
    let mut copies: Vec<(usize, Vec<f64>)> = Vec::new();
    for (i, v) in views.iter().enumerate() {
        let col = std::slice::from_raw_parts(v.addr as *const f64, n);
        let range = v.addr..v.addr + bytes;
        if range.start < out.end && out.start < range.end {
            copies.push((i, col.to_vec()));
        }
        cols.push(col);
    }
    for (i, copy) in copies {
        owned.push(copy);
        let last = owned.last().expect("just pushed");
        cols[i] = std::slice::from_raw_parts(last.as_ptr(), n);
    }
    cols
}

/// Validate the shape arguments of `call_batch_raw` / `call_batch_raw_par`
/// before anything is sized by them.
///
/// `inputs_flat` must hold exactly `n_vars · n_points` values (the product is
/// checked: it wraps in release, and a wrapped product that happened to equal
/// the list length let a `2**63`-long slice range through to panic). The
/// output buffer holds `n_points` values, and when there are no inputs
/// nothing else bounds it — `call_batch_raw([], 0, 2**40)` asked for 8 TiB
/// and aborted the process — so its size is checked against the machine, the
/// active `Budget(max_bytes=…)` and `RLIMIT_AS` first (`E-BUDGET-*`).
fn check_batch_raw_shape(
    inputs_len: usize,
    n_vars: usize,
    n_points: usize,
    n_inputs: usize,
) -> PyResult<()> {
    let expected = n_vars.checked_mul(n_points);
    if expected != Some(inputs_len) {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "inputs_flat length {inputs_len} != n_vars({n_vars}) * n_points({n_points})"
        )));
    }
    if n_vars != n_inputs {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "expected {n_inputs} variables, got {n_vars}"
        )));
    }
    // Half a MiB of output or less is not worth a probe.
    if n_points > 1 << 16 {
        let bytes = u64::try_from(n_points)
            .ok()
            .and_then(|n| n.checked_mul(std::mem::size_of::<f64>() as u64))
            .unwrap_or(u64::MAX);
        // `preflight_bytes` has no machine ceiling where physical memory
        // cannot be read (Windows); stand in with 256 GiB there.
        let fallback =
            alkahest_core::budget::memory::physical_memory().map_or(1 << 38, |_| u64::MAX);
        let checked = if bytes > fallback {
            Err(alkahest_core::budget::BudgetTrip::Oversized {
                requested: bytes,
                ceiling: fallback,
            })
        } else {
            alkahest_core::budget::preflight_bytes(bytes)
        };
        checked.map_err(|trip| {
            Python::attach(|py| {
                let exc_type = py.get_type::<PyBudgetExceededError>();
                make_structured_err(py, &exc_type, &trip)
            })
        })?;
    }
    Ok(())
}

#[pymethods]
impl PyCompiledFn {
    /// Zero-copy batch evaluation over NumPy arrays (internal: used by
    /// `numpy_eval` / `numpy_eval_par`).
    ///
    /// `inputs` holds one C-contiguous float64 array per input variable and
    /// `output` a writable one; all have the same number of elements. The
    /// arrays are read and written in place with the GIL released.
    #[pyo3(signature = (inputs, output, parallel = false))]
    fn _call_batch_arrays(
        &self,
        py: Python<'_>,
        inputs: &Bound<'_, PyList>,
        output: &Bound<'_, PyAny>,
        parallel: bool,
    ) -> PyResult<()> {
        let out = array_view(output, true, "output")?;
        let n = out.len();
        if inputs.len() != self.inner.n_inputs {
            return Err(PyValueError::new_err(format!(
                "expected {} input array(s), got {}",
                self.inner.n_inputs,
                inputs.len()
            )));
        }
        let views: Vec<ArrayView> = inputs
            .iter()
            .map(|a| array_view(&a, false, "each input"))
            .collect::<PyResult<_>>()?;
        if let Some(v) = views.iter().find(|v| v.len() != n) {
            return Err(PyValueError::new_err(format!(
                "all input arrays must have {n} elements, got {}",
                v.len()
            )));
        }
        if n == 0 {
            return Ok(());
        }
        let out_range = out.addr..out.addr + n * std::mem::size_of::<f64>();
        let mut owned = Vec::new();
        // SAFETY: `inputs` and `output` stay referenced by this frame for the
        // whole call, and an array with a live reference cannot be resized;
        // every view was validated as `n` contiguous f64 values.
        let cols = unsafe { batch_columns(&views, n, out_range, &mut owned) };
        let out_slice: &mut [f64] =
            unsafe { std::slice::from_raw_parts_mut(out.addr as *mut f64, n) };
        let f = self.batch_fn(py, n);
        py.detach(|| {
            #[cfg(feature = "parallel")]
            if parallel {
                return f.call_batch_par(&cols, out_slice);
            }
            let _ = parallel;
            f.call_batch(&cols, out_slice)
        });
        Ok(())
    }

    /// Evaluate at **one point**, given as a single sequence of floats.
    ///
    /// `f([1.0, 2.0])` — one argument holding every input value, not one
    /// argument per input. To evaluate over arrays of points instead, use
    /// `alkahest.numpy_eval(f, xs, ys)`, which takes the arrays as separate
    /// positional arguments.
    #[pyo3(signature = (*args))]
    fn __call__(&self, args: &Bound<'_, PyTuple>) -> PyResult<f64> {
        let n = self.inner.n_inputs;
        // Spelled as *args so that `f(1.0, 2.0)` — the natural guess — is
        // answered with the convention rather than with PyO3's arity message.
        if args.len() != 1 {
            return Err(PyTypeError::new_err(format!(
                "CompiledFn takes one argument: the {n} input value(s) as a single sequence, \
                 e.g. f([1.0, 2.0]) — got {} positional arguments. To evaluate over arrays of \
                 points use alkahest.numpy_eval(f, xs, ys), which does take one argument per \
                 input variable.",
                args.len()
            )));
        }
        let arg = args.get_item(0)?;
        let inputs: Vec<f64> = arg.extract().map_err(|_| {
            PyTypeError::new_err(format!(
                "CompiledFn takes the {n} input value(s) as a single sequence, e.g. f([1.0, 2.0]); \
                 got {}. To evaluate over arrays of points use alkahest.numpy_eval(f, xs, ys).",
                py_type_name(&arg)
            ))
        })?;
        if inputs.len() != n {
            return Err(PyValueError::new_err(format!(
                "expected {} inputs, got {}; CompiledFn evaluates one point per call — the \
                 sequence holds one value per input variable, not one point per element (use \
                 alkahest.numpy_eval(f, xs, ys) for a batch)",
                n,
                inputs.len()
            )));
        }
        Ok(self.inner.call(&inputs))
    }

    #[getter]
    fn n_inputs(&self) -> usize {
        self.inner.n_inputs
    }

    fn __repr__(&self) -> String {
        format!(
            "<CompiledFn n_inputs={} tier={}>",
            self.inner.n_inputs,
            compile_tier_name(self.inner.compile_tier())
        )
    }

    /// Backend that evaluates single-point calls: ``"interpreter"``,
    /// ``"cranelift"`` or ``"llvm"``.
    #[getter]
    fn tier(&self) -> &'static str {
        compile_tier_name(self.inner.compile_tier())
    }

    /// Backend the batch entry points have settled on after the first batch
    /// large enough to recompile for — ``"interpreter"`` when no native backend
    /// is available — or ``None`` before any such batch (diagnostics).
    #[getter]
    fn _batch_tier(&self) -> Option<&'static str> {
        self.batch
            .borrow()
            .as_ref()
            .map(|f| compile_tier_name(f.compile_tier()))
    }

    /// Batch-evaluate over N points (Phase 25 — NumPy/JAX array evaluation).
    ///
    /// `inputs_flat` is a flat list of length `n_vars * n_points` laid out
    /// var-major: `[x0[0], x0[1], …, x1[0], x1[1], …]`.
    ///
    /// Returns a flat list of N outputs.  In Python this is wrapped by the
    /// `alkahest.numpy_eval` helper that handles the buffer-protocol conversion.
    fn call_batch_raw(
        &self,
        py: Python<'_>,
        inputs_flat: Vec<f64>,
        n_vars: usize,
        n_points: usize,
    ) -> PyResult<Vec<f64>> {
        check_batch_raw_shape(inputs_flat.len(), n_vars, n_points, self.inner.n_inputs)?;
        let cols: Vec<&[f64]> = (0..n_vars)
            .map(|i| &inputs_flat[i * n_points..(i + 1) * n_points])
            .collect();
        let mut output = vec![0.0f64; n_points];
        let f = self.batch_fn(py, n_points);
        f.call_batch(&cols, &mut output);
        Ok(output)
    }

    /// Parallel batch evaluation using Rayon (requires `--features parallel`).
    ///
    /// Identical to :meth:`call_batch_raw` but distributes the N points across
    /// all available CPU cores.  The GIL is released during evaluation so other
    /// Python threads are not blocked.
    ///
    /// Use :func:`alkahest.numpy_eval_par` for a NumPy-friendly wrapper.
    #[cfg(feature = "parallel")]
    fn call_batch_raw_par(
        &self,
        py: Python<'_>,
        inputs_flat: Vec<f64>,
        n_vars: usize,
        n_points: usize,
    ) -> PyResult<Vec<f64>> {
        check_batch_raw_shape(inputs_flat.len(), n_vars, n_points, self.inner.n_inputs)?;
        let cols: Vec<&[f64]> = (0..n_vars)
            .map(|i| &inputs_flat[i * n_points..(i + 1) * n_points])
            .collect();
        let mut output = vec![0.0f64; n_points];
        let f = self.batch_fn(py, n_points);
        // Release the GIL for the duration of parallel evaluation so other
        // Python threads can run while Rayon works on the native side.
        py.detach(|| {
            f.call_batch_par(&cols, &mut output);
        });
        Ok(output)
    }

    /// Fast-path batch evaluation directly against buffer-protocol objects
    /// (NumPy `float64` arrays, `array.array('d', …)`, memoryviews, …).
    ///
    /// Unlike :meth:`call_batch_raw`, this never materialises a Python list
    /// or `float` object per element: each input array's contents are copied
    /// into a native `Vec<f64>` in one bulk `memcpy`-style operation (via
    /// PyO3's buffer protocol), the compiled function runs with the GIL
    /// released, and the result is written back into the caller-supplied
    /// `output` buffer the same way.
    ///
    /// `inputs` must contain exactly `n_inputs` buffers, each of length
    /// `n_points`, C-contiguous, and holding `float64` elements. `output`
    /// must be a writable buffer of the same shape (e.g. `numpy.empty`).
    ///
    /// This is the method used internally by :func:`alkahest.numpy_eval`;
    /// most callers should use that helper rather than calling this
    /// directly.
    #[cfg(any(not(Py_LIMITED_API), Py_3_11))]
    fn call_batch_buffer(
        &self,
        py: Python<'_>,
        inputs: Vec<PyBuffer<f64>>,
        output: PyBuffer<f64>,
    ) -> PyResult<()> {
        let n_points = output.item_count();
        let cols = extract_batch_columns(&inputs, self.inner.n_inputs, n_points, py)?;
        let col_refs: Vec<&[f64]> = cols.iter().map(|v| v.as_slice()).collect();

        let mut out_vec = vec![0.0f64; n_points];
        let f = self.batch_fn(py, n_points);
        py.detach(|| {
            f.call_batch(&col_refs, &mut out_vec);
        });

        output.copy_from_slice(py, &out_vec).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("failed to write output buffer: {e}"))
        })
    }

    /// Parallel counterpart to :meth:`call_batch_buffer` (requires
    /// `--features parallel`). Distributes the `n_points` evaluations across
    /// all available CPU cores via Rayon; the GIL is released for the
    /// duration of the native call.
    ///
    /// Used internally by :func:`alkahest.numpy_eval_par`.
    #[cfg(all(feature = "parallel", any(not(Py_LIMITED_API), Py_3_11)))]
    fn call_batch_buffer_par(
        &self,
        py: Python<'_>,
        inputs: Vec<PyBuffer<f64>>,
        output: PyBuffer<f64>,
    ) -> PyResult<()> {
        let n_points = output.item_count();
        let cols = extract_batch_columns(&inputs, self.inner.n_inputs, n_points, py)?;
        let col_refs: Vec<&[f64]> = cols.iter().map(|v| v.as_slice()).collect();

        let mut out_vec = vec![0.0f64; n_points];
        let f = self.batch_fn(py, n_points);
        py.detach(|| {
            f.call_batch_par(&col_refs, &mut out_vec);
        });

        output.copy_from_slice(py, &out_vec).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("failed to write output buffer: {e}"))
        })
    }
}

/// Shared validation + bulk-copy helper for [`PyCompiledFn::call_batch_buffer`]
/// and [`PyCompiledFn::call_batch_buffer_par`].
///
/// Copies each input buffer into an owned `Vec<f64>` via a single
/// `PyBuffer::to_vec` bulk copy (no per-element Python object boxing), after
/// validating shapes so the native `call_batch` call is safe.
#[cfg(any(not(Py_LIMITED_API), Py_3_11))]
fn extract_batch_columns(
    inputs: &[PyBuffer<f64>],
    n_inputs: usize,
    n_points: usize,
    py: Python<'_>,
) -> PyResult<Vec<Vec<f64>>> {
    if inputs.len() != n_inputs {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "expected {} input array(s), got {}",
            n_inputs,
            inputs.len()
        )));
    }
    inputs
        .iter()
        .map(|buf| {
            if buf.item_count() != n_points {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "all input arrays must have length {n_points}, got {}",
                    buf.item_count()
                )));
            }
            if !buf.is_c_contiguous() {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "input arrays must be C-contiguous (use np.ascontiguousarray)",
                ));
            }
            buf.to_vec(py).map_err(|e| {
                pyo3::exceptions::PyValueError::new_err(format!("failed to read input buffer: {e}"))
            })
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Compiled expression cache
// ---------------------------------------------------------------------------

/// Content-addressed cache of JIT-compiled functions.
///
/// Because Alkahest hash-conses expressions, the same expression tree always
/// produces the same ``ExprId``.  ``CompileCache`` exploits this to skip
/// recompilation: the first ``compile()`` call JIT-compiles the expression;
/// subsequent calls with the same ``(expr, inputs)`` pair return the cached
/// result in O(1) time.
///
/// Example::
///
///     cache = alkahest.CompileCache()
///     x = alkahest.symbol("x")
///     expr = x ** 2
///
///     f = cache.compile(expr, [x])   # compiles
///     g = cache.compile(expr, [x])   # cache hit — same CompiledFn
///
///     assert f(3.0) == 9.0
///     print(cache.stats())           # {'len': 1, 'compiles': 1, 'hits': 1, 'hit_rate': 0.5}
#[pyclass(name = "CompileCache", unsendable)]
struct PyCompileCache {
    inner: CoreCompileCache,
    /// The pool the cached entries' ids index.  The core cache is keyed by
    /// `ExprId`, which only means something inside one pool, so an entry
    /// compiled from one pool must never be handed out for another pool's
    /// expression that happens to share its id.  Set by the first `compile`,
    /// released by `clear`.
    pool: Option<Py<PyExprPool>>,
}

#[pymethods]
impl PyCompileCache {
    /// Create a new, empty compile cache.
    #[new]
    fn new() -> Self {
        PyCompileCache {
            inner: CoreCompileCache::new(),
            pool: None,
        }
    }

    /// Compile `expr` with the given `inputs`, returning a cached :class:`CompiledFn`.
    ///
    /// The first call for a given ``(expr, inputs)`` pair JIT-compiles the
    /// expression.  Subsequent calls return the same :class:`CompiledFn`
    /// without recompilation.
    ///
    /// Parameters
    /// ----------
    /// expr : Expr
    ///     The expression to compile.
    /// inputs : list[Expr]
    ///     Ordered list of symbolic input variables.
    ///
    /// Returns
    /// -------
    /// CompiledFn
    fn compile(
        &mut self,
        py: Python<'_>,
        expr: PyRef<PyExpr>,
        inputs: &Bound<'_, PyList>,
    ) -> PyResult<PyCompiledFn> {
        let input_ids: Vec<ExprId> = inputs
            .iter()
            .map(|item| {
                let e = extract_expr_in(&item, &expr.pool, "CompileCache.compile", "an input")?;
                Ok(e.id)
            })
            .collect::<PyResult<_>>()?;

        match &self.pool {
            Some(p) if !p.is(&expr.pool) => {
                return Err(cross_pool_err(
                    "[E-POOL-001] CompileCache.compile(): this cache holds functions compiled \
                     from a different ExprPool; use one CompileCache per pool (or clear() it)"
                        .to_string(),
                ))
            }
            Some(_) => {}
            None => self.pool = Some(expr.pool.clone_ref(py)),
        }
        let pool_ref = expr.pool.borrow(py);
        let arc = self
            .inner
            .compile(expr.id, &input_ids, &pool_ref.inner)
            .map_err(jit_compile_error_to_py)?;
        drop(pool_ref);

        Ok(PyCompiledFn::with_source(
            arc,
            expr.pool.clone_ref(py),
            expr.id,
            input_ids,
            alkahest_core::CodegenOptions::default(),
        ))
    }

    /// Number of ``(expr, inputs)`` pairs currently cached.
    #[getter]
    fn len(&self) -> usize {
        self.inner.len()
    }

    /// ``True`` if the cache contains no entries.
    #[getter]
    fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Remove all cached entries.
    ///
    /// Live :class:`CompiledFn` objects already returned to Python callers
    /// remain valid — they hold an independent reference to the compiled code.
    fn clear(&mut self) {
        self.inner.clear();
        self.pool = None;
    }

    /// ``True`` if a compiled function for ``(expr, inputs)`` is in the cache.
    fn contains(
        &self,
        py: Python<'_>,
        expr: PyRef<PyExpr>,
        inputs: &Bound<'_, PyList>,
    ) -> PyResult<bool> {
        let input_ids: Vec<ExprId> = inputs
            .iter()
            .map(|item| {
                let e = extract_expr_in(&item, &expr.pool, "CompileCache.contains", "an input")?;
                Ok(e.id)
            })
            .collect::<PyResult<_>>()?;
        let _ = py;
        // Entries from another pool are not this expression's, whatever their id.
        let same_pool = self.pool.as_ref().is_some_and(|p| p.is(&expr.pool));
        Ok(same_pool && self.inner.contains(expr.id, &input_ids))
    }

    /// Return a dict with cache statistics.
    ///
    /// Keys: ``len``, ``compiles``, ``hits``, ``hit_rate``.
    fn stats(&self) -> std::collections::HashMap<&'static str, f64> {
        let mut m = std::collections::HashMap::new();
        m.insert("len", self.inner.len() as f64);
        m.insert("compiles", self.inner.compile_count() as f64);
        m.insert("hits", self.inner.hit_count() as f64);
        m.insert("hit_rate", self.inner.hit_rate());
        m
    }

    fn __repr__(&self) -> String {
        format!(
            "<CompileCache len={} hits={} compiles={}>",
            self.inner.len(),
            self.inner.hit_count(),
            self.inner.compile_count(),
        )
    }
}

// ---------------------------------------------------------------------------
// Phase 22 — Ball arithmetic
// ---------------------------------------------------------------------------

#[pyclass(from_py_object, name = "ArbBall")]
#[derive(Clone)]
struct PyArbBall {
    inner: CoreArbBall,
}

#[pymethods]
impl PyArbBall {
    /// Create a real ball `[mid ± rad]`.
    #[new]
    #[pyo3(signature = (mid, rad=0.0, prec=128))]
    fn new(mid: f64, rad: f64, prec: u32) -> PyResult<Self> {
        // `rug::Float::with_val` panics on prec 0, and the radius path inside
        // `from_midpoint_radius` doubles it — see `checked_prec`.
        let prec = checked_prec(prec)?;
        Ok(PyArbBall {
            inner: CoreArbBall::from_midpoint_radius(mid, rad, prec),
        })
    }

    /// Midpoint rounded to the nearest `f64`.
    ///
    /// This is a **lossy** readout: past ~16 digits `mid ± rad` read through
    /// the `f64` accessors is *not* an enclosure.  Use `mid_str`,
    /// `mid_exact` or `to_mpf` for the full-precision midpoint, and
    /// `lo` / `hi` for outward-rounded `f64` bounds.
    #[getter]
    fn mid(&self) -> f64 {
        self.inner.mid_f64()
    }

    /// Working precision of the ball, in bits.
    #[getter]
    fn prec(&self) -> u32 {
        self.inner.prec
    }

    /// Midpoint as a decimal string carrying every digit of the stored
    /// binary value (round-trips exactly), e.g. `"1.2020569...e0"`.
    fn mid_str(&self) -> String {
        float_to_dec_string(&self.inner.mid)
    }

    /// Radius as a decimal string (full precision, no `f64` underflow).
    fn rad_str(&self) -> String {
        float_to_dec_string(&self.inner.rad)
    }

    /// Midpoint as an exact `fractions.Fraction`.
    fn mid_exact<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        float_to_fraction(py, &self.inner.mid)
    }

    /// Radius as an exact `fractions.Fraction`.
    fn rad_exact<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        float_to_fraction(py, &self.inner.rad)
    }

    /// `(mid, rad)` as `mpmath.mpf` values, exact conversions of the stored
    /// binary floats (requires `mpmath`).
    fn to_mpf<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        let mpmath = py.import("mpmath")?;
        let ctx = mpmath.getattr("mp")?;
        let mpf = mpmath.getattr("mpf")?;
        let prec = self.inner.mid.prec().max(self.inner.rad.prec());
        let old = ctx.getattr("prec")?;
        ctx.setattr("prec", prec)?;
        let r = (|| -> PyResult<_> {
            let conv = |f: &rug::Float| -> PyResult<Bound<'py, PyAny>> {
                // Exact: build from (sign, mantissa, exp, bitcount) via Fraction.
                let q = float_to_fraction(py, f)?;
                let n = q.getattr("numerator")?;
                let d = q.getattr("denominator")?;
                mpf.call1((n,))?
                    .call_method1("__truediv__", (mpf.call1((d,))?,))
            };
            Ok((conv(&self.inner.mid)?, conv(&self.inner.rad)?))
        })();
        ctx.setattr("prec", old)?;
        r
    }

    /// Radius, rounded **up** to `f64`.
    ///
    /// Nearest-rounding here would report a radius smaller than the true one
    /// and turn a valid enclosure into an invalid one at the Python boundary.
    #[getter]
    fn rad(&self) -> f64 {
        self.inner.rad.to_f64_round(rug::float::Round::Up)
    }

    /// Lower endpoint, rounded **down** to `f64`.
    ///
    /// The ball is computed at `prec` bits — far finer than `f64` — so a
    /// nearest-rounded endpoint can land *inside* the true interval. A caller
    /// writing `lo <= v <= hi` would then get `False` for a value the ball
    /// genuinely encloses, which defeats the entire purpose of rigorous
    /// arithmetic. Rounding outward keeps the `f64` view a valid enclosure of
    /// the exact one, at the cost of being at most one ulp wider.
    #[getter]
    fn lo(&self) -> f64 {
        self.inner.lo().to_f64_round(rug::float::Round::Down)
    }

    /// Upper endpoint, rounded **up** to `f64`. See [`lo`].
    #[getter]
    fn hi(&self) -> f64 {
        self.inner.hi().to_f64_round(rug::float::Round::Up)
    }

    fn contains(&self, v: f64) -> bool {
        self.inner.contains(v)
    }

    /// True if the ball has zero radius (a single exact value).
    #[getter]
    fn is_exact(&self) -> bool {
        self.inner.is_exact()
    }

    fn __add__(&self, other: &PyArbBall) -> PyArbBall {
        PyArbBall {
            inner: self.inner.clone() + other.inner.clone(),
        }
    }

    fn __sub__(&self, other: &PyArbBall) -> PyArbBall {
        PyArbBall {
            inner: self.inner.clone() - other.inner.clone(),
        }
    }

    fn __mul__(&self, other: &PyArbBall) -> PyArbBall {
        PyArbBall {
            inner: self.inner.clone() * other.inner.clone(),
        }
    }

    fn __truediv__(&self, other: &PyArbBall) -> PyResult<PyArbBall> {
        (self.inner.clone() / other.inner.clone())
            .map(|b| PyArbBall { inner: b })
            .ok_or_else(|| {
                pyo3::exceptions::PyZeroDivisionError::new_err("division by a ball containing zero")
            })
    }

    fn __neg__(&self) -> PyArbBall {
        PyArbBall {
            inner: -self.inner.clone(),
        }
    }

    fn sin(&self) -> PyArbBall {
        PyArbBall {
            inner: self.inner.sin(),
        }
    }
    fn cos(&self) -> PyArbBall {
        PyArbBall {
            inner: self.inner.cos(),
        }
    }
    fn exp(&self) -> PyArbBall {
        PyArbBall {
            inner: self.inner.exp(),
        }
    }

    fn log(&self) -> PyResult<PyArbBall> {
        self.inner
            .log()
            .map(|b| PyArbBall { inner: b })
            .ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err(
                    "log undefined for a ball containing non-positive values",
                )
            })
    }

    fn sqrt(&self) -> PyResult<PyArbBall> {
        self.inner
            .sqrt()
            .map(|b| PyArbBall { inner: b })
            .ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err(
                    "sqrt undefined for a ball containing negative values",
                )
            })
    }

    fn __repr__(&self) -> String {
        // Show enough digits of the midpoint to match the radius, and the
        // radius from the MPFR value (the f64 radius underflows to 0).
        let rad = &self.inner.rad;
        let mid = &self.inner.mid;
        let digits = if rad.is_zero() || !rad.is_finite() || !mid.is_finite() || mid.is_zero() {
            6
        } else {
            let d = mid.get_exp().unwrap_or(0) as f64 - rad.get_exp().unwrap_or(0) as f64;
            ((d * std::f64::consts::LOG10_2).ceil() as i64 + 2).clamp(6, 100_000) as usize
        };
        let m = mid.to_string_radix(10, Some(digits));
        let r = rad.to_string_radix(10, Some(3));
        format!("ArbBall({m} ± {r})")
    }

    fn __str__(&self) -> String {
        self.__repr__()
    }

    /// Pickle support: the midpoint and radius as their exact binary values
    /// (`mantissa · 2^exp` at each float's own precision), never decimals, so
    /// a round trip is bit-for-bit at any precision.
    fn __reduce__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let helper = py
            .import("alkahest._pickle")?
            .getattr("_unpickle_arb_ball")?;
        let args = (
            self.inner.prec,
            float_pickle_state(py, &self.inner.mid)?,
            float_pickle_state(py, &self.inner.rad)?,
        );
        (helper, args).into_py_any(py)
    }

    /// Rebuild a ball pickled by `__reduce__`. Private.
    #[staticmethod]
    fn _from_pickle(
        prec: u32,
        mid: &Bound<'_, PyAny>,
        rad: &Bound<'_, PyAny>,
    ) -> PyResult<PyArbBall> {
        let prec = checked_prec(prec)?;
        let mid = float_from_pickle_state(mid)?;
        let rad = float_from_pickle_state(rad)?;
        if rad.is_sign_negative() && !rad.is_zero() {
            return Err(PyValueError::new_err(
                "pickled ArbBall has a negative radius",
            ));
        }
        Ok(PyArbBall {
            inner: CoreArbBall { mid, rad, prec },
        })
    }
}

/// `(precision, tag, mantissa, exponent)` for one MPFR float: the value is
/// exactly `mantissa · 2^exponent` when `tag == "f"`; `"+0"`, `"-0"`,
/// `"+inf"`, `"-inf"` and `"nan"` carry no mantissa.
fn float_pickle_state(py: Python<'_>, f: &rug::Float) -> PyResult<Py<PyAny>> {
    let prec = f.prec();
    let zero = 0i64.into_py_any(py)?;
    let state = if f.is_nan() {
        (prec, "nan", zero, 0i64).into_py_any(py)?
    } else if f.is_infinite() {
        let tag = if f.is_sign_negative() { "-inf" } else { "+inf" };
        (prec, tag, zero, 0i64).into_py_any(py)?
    } else if f.is_zero() {
        let tag = if f.is_sign_negative() { "-0" } else { "+0" };
        (prec, tag, zero, 0i64).into_py_any(py)?
    } else {
        let (m, e) = f
            .to_integer_exp()
            .ok_or_else(|| PyValueError::new_err("ball endpoint is not finite"))?;
        (prec, "f", bigint::int_to_py(py, &m)?, i64::from(e)).into_py_any(py)?
    };
    Ok(state)
}

/// Inverse of [`float_pickle_state`]; validates instead of rounding, so a
/// payload that does not describe a float exactly is refused.
fn float_from_pickle_state(state: &Bound<'_, PyAny>) -> PyResult<rug::Float> {
    let (prec, tag, mant, exp): (u32, String, Bound<'_, PyAny>, i64) = state.extract()?;
    if prec < rug::float::prec_min() || prec > rug::float::prec_max() {
        return Err(PyValueError::new_err(format!(
            "pickled float has an invalid precision {prec}"
        )));
    }
    let special = |v: rug::float::Special| rug::Float::with_val(prec, v);
    Ok(match tag.as_str() {
        "nan" => special(rug::float::Special::Nan),
        "+inf" => special(rug::float::Special::Infinity),
        "-inf" => special(rug::float::Special::NegInfinity),
        "+0" => special(rug::float::Special::Zero),
        "-0" => special(rug::float::Special::NegZero),
        "f" => {
            let m = bigint::int_from_py(&mant)?;
            if m == 0 || u64::from(m.significant_bits()) > u64::from(prec) {
                return Err(PyValueError::new_err(
                    "pickled float mantissa does not fit its precision",
                ));
            }
            let e = i32::try_from(exp)
                .map_err(|_| PyValueError::new_err("pickled float exponent out of range"))?;
            let mut f = rug::Float::with_val(prec, m);
            f <<= e;
            if !f.is_finite() || f.is_zero() {
                return Err(PyValueError::new_err("pickled float exponent out of range"));
            }
            f
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "pickled float has an unknown tag {other:?}"
            )))
        }
    })
}

fn float_to_dec_string(f: &rug::Float) -> String {
    f.to_string_radix(10, None)
}

fn float_to_fraction<'py>(py: Python<'py>, f: &rug::Float) -> PyResult<Bound<'py, PyAny>> {
    let q = f
        .to_rational()
        .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("ball endpoint is not finite"))?;
    let int = py.get_type::<pyo3::types::PyInt>();
    let n = int.call1((q.numer().to_string(),))?;
    let d = int.call1((q.denom().to_string(),))?;
    py.import("fractions")?.getattr("Fraction")?.call1((n, d))
}

/// Evaluate a symbolic expression using rigorous interval (ball) arithmetic.
///
/// `bindings` is a dict mapping Expr → ArbBall.
#[pyfunction]
#[pyo3(name = "interval_eval", signature = (expr, bindings, prec=None))]
fn py_interval_eval(
    py: Python<'_>,
    expr: PyRef<PyExpr>,
    bindings: &Bound<'_, PyDict>,
    prec: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyArbBall> {
    // Past `u32` is as out of range as past `MAX_PRECISION_BITS`: one
    // `ValueError` for both, not an `OverflowError` for the first.
    let prec = match prec {
        None => 128,
        Some(ob) => int_arg::<u32>(ob)?.unwrap_or(u32::MAX),
    };
    let prec = checked_prec(prec)?;
    let pool = expr.pool.borrow(py);
    guard_depth(&pool.inner, expr.id)?;
    let mut eval = CoreIntervalEval::new(prec);
    for (key, value) in bindings.iter() {
        let var = extract_expr_in(&key, &expr.pool, "interval_eval", "a binding key")?;
        let ball: PyRef<PyArbBall> = value.extract()?;
        eval.bind(var.id, ball.inner.clone());
    }
    let result = eval.eval(expr.id, &pool.inner).ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err(
            "expression could not be evaluated with ball arithmetic",
        )
    })?;
    Ok(PyArbBall { inner: result })
}

/// Structured result returned by the unified evaluator (stable top-level).
#[pyclass(name = "EvaluationResult")]
struct PyEvaluationResult {
    value: Py<PyAny>,
    status: String,
    backend: String,
    requested_mode: String,
    requested_precision_bits: Option<u32>,
    achieved_precision_bits: Option<u32>,
    enclosure: Option<Py<PyArbBall>>,
    reason: Option<String>,
}

#[pymethods]
impl PyEvaluationResult {
    #[getter]
    fn value(&self, py: Python<'_>) -> Py<PyAny> {
        self.value.clone_ref(py)
    }
    #[getter]
    fn status(&self) -> &str {
        &self.status
    }
    #[getter]
    fn backend(&self) -> &str {
        &self.backend
    }
    #[getter]
    fn requested_mode(&self) -> &str {
        &self.requested_mode
    }
    #[getter]
    fn requested_precision_bits(&self) -> Option<u32> {
        self.requested_precision_bits
    }
    #[getter]
    fn achieved_precision_bits(&self) -> Option<u32> {
        self.achieved_precision_bits
    }
    #[getter]
    fn enclosure(&self, py: Python<'_>) -> Option<Py<PyArbBall>> {
        self.enclosure.as_ref().map(|ball| ball.clone_ref(py))
    }
    #[getter]
    fn reason(&self) -> Option<&str> {
        self.reason.as_deref()
    }
    #[getter]
    fn is_enclosure(&self) -> bool {
        self.enclosure.is_some()
    }

    /// Pickle support: every field, the enclosure as an exact `ArbBall`.
    fn __reduce__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let helper = py
            .import("alkahest._pickle")?
            .getattr("_unpickle_evaluation_result")?;
        let args = (
            self.value.clone_ref(py),
            self.status.clone(),
            self.backend.clone(),
            self.requested_mode.clone(),
            self.requested_precision_bits,
            self.achieved_precision_bits,
            self.enclosure.as_ref().map(|b| b.clone_ref(py)),
            self.reason.clone(),
        );
        (helper, args).into_py_any(py)
    }

    /// Rebuild a result pickled by `__reduce__`. Private.
    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (value, status, backend, requested_mode, requested_precision_bits=None, achieved_precision_bits=None, enclosure=None, reason=None))]
    fn _from_pickle(
        value: Py<PyAny>,
        status: String,
        backend: String,
        requested_mode: String,
        requested_precision_bits: Option<u32>,
        achieved_precision_bits: Option<u32>,
        enclosure: Option<Py<PyArbBall>>,
        reason: Option<String>,
    ) -> PyEvaluationResult {
        PyEvaluationResult {
            value,
            status,
            backend,
            requested_mode,
            requested_precision_bits,
            achieved_precision_bits,
            enclosure,
            reason,
        }
    }
}

/// The Python type name of `value`, for error messages. Never fails: a type
/// whose `__name__` cannot be read is reported as `<unknown>` rather than
/// replacing the caller's real error with a second one.
fn py_type_name(value: &Bound<'_, PyAny>) -> String {
    value
        .get_type()
        .name()
        .map(|n| n.to_string())
        .unwrap_or_else(|_| "<unknown>".to_string())
}

/// `value.<attr>` as an exact integer (converted by bytes, so with no digit
/// limit), or `None` if the attribute is missing or is not an integer.
fn attr_as_integer(value: &Bound<'_, PyAny>, attr: &str) -> Option<Integer> {
    bigint::int_from_py(&value.getattr(attr).ok()?).ok()
}

fn exact_binding(value: &Bound<'_, PyAny>) -> PyResult<Rational> {
    if let Ok(integer) = value.extract::<i64>() {
        return Ok(Rational::from(integer));
    }
    // `value.getattr("numerator")?` used to propagate a bare `AttributeError`
    // for anything that is neither an int nor a `Fraction` — including an
    // `Expr`, which is the obvious thing to pass as `residue(f, z, point)`.
    // That error named this function's implementation rather than the caller's
    // mistake, and `AttributeError` is not an `AlkahestError`, so it escaped
    // `except ak.AlkahestError` entirely. Probe instead of propagate.
    let (numerator, denominator) = match (
        attr_as_integer(value, "numerator"),
        attr_as_integer(value, "denominator"),
    ) {
        (Some(n), Some(d)) => (n, d),
        _ => {
            return Err(PyTypeError::new_err(format!(
                "exact bindings must be int or fractions.Fraction, got {}",
                py_type_name(value)
            )))
        }
    };
    if denominator == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "exact binding denominator must be non-zero",
        ));
    }
    Ok(Rational::from((numerator, denominator)))
}

#[pyfunction]
#[pyo3(name = "evaluate", signature = (expr, bindings, *, mode = "auto", precision_bits = None))]
fn py_evaluate(
    py: Python<'_>,
    expr: PyRef<PyExpr>,
    bindings: &Bound<'_, PyDict>,
    mode: &str,
    precision_bits: Option<u32>,
) -> PyResult<PyEvaluationResult> {
    if !matches!(mode, "auto" | "exact" | "f64" | "interval" | "complex") {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "mode must be 'auto', 'exact', 'f64', 'complex', or 'interval'",
        ));
    }
    if let Some(p) = precision_bits {
        checked_prec(p)?;
    }
    let pool = expr.pool.borrow(py);
    guard_depth(&pool.inner, expr.id)?;
    // Each backend's core call below runs with the GIL released (see
    // `py_integrate`); bindings are converted to Rust values before it.
    let (id, pool_ref) = (expr.id, &pool.inner);
    let wants_interval = mode == "interval"
        || (mode == "auto"
            && (precision_bits.is_some()
                || bindings
                    .iter()
                    .any(|(_, v)| v.is_instance_of::<PyArbBall>())));
    if wants_interval {
        let precision = precision_bits.unwrap_or(128);
        let mut evaluator = CoreIntervalEval::new(precision);
        for (key, value) in bindings.iter() {
            let var = extract_expr_in(&key, &expr.pool, "evaluate", "a binding key")?;
            let ball: PyRef<PyArbBall> = value
                .extract()
                .map_err(|_| PyTypeError::new_err("interval bindings must be ArbBall values"))?;
            evaluator.bind(var.id, ball.inner.clone());
        }
        let evaluator = &evaluator;
        let result = py.detach(|| core_eval_interval(id, pool_ref, evaluator));
        return Ok(match result {
            Ok(ball) => {
                let py_ball = Py::new(py, PyArbBall { inner: ball })?;
                PyEvaluationResult {
                    value: py_ball.clone_ref(py).into_py_any(py)?,
                    status: "ok".into(),
                    backend: "mpfr_ball".into(),
                    requested_mode: mode.into(),
                    requested_precision_bits: precision_bits,
                    achieved_precision_bits: Some(precision),
                    enclosure: Some(py_ball),
                    reason: None,
                }
            }
            Err(error) => PyEvaluationResult {
                value: py.None(),
                status: "unsupported".into(),
                backend: "none".into(),
                requested_mode: mode.into(),
                requested_precision_bits: precision_bits,
                achieved_precision_bits: None,
                enclosure: None,
                reason: Some(error.reason.code().to_owned()),
            },
        });
    }

    let wants_complex = mode == "complex"
        || (mode == "auto"
            && bindings
                .iter()
                .any(|(_, v)| try_strict_complex_binding(&v).is_some()));
    if wants_complex {
        let mut env = std::collections::HashMap::new();
        for (key, value) in bindings.iter() {
            let var = extract_expr_in(&key, &expr.pool, "evaluate", "a binding key")?;
            env.insert(
                var.id,
                try_complex_binding(&value).ok_or_else(|| {
                    PyTypeError::new_err(
                        "complex bindings must be complex numbers (or real scalars in mode='complex')",
                    )
                })?,
            );
        }
        let env = &env;
        let result = py.detach(|| core_eval_complex_f64(id, pool_ref, env));
        return Ok(match result {
            Ok(value) => {
                let pc = PyComplex::from_doubles(py, value.re, value.im);
                PyEvaluationResult {
                    value: pc.into_py_any(py)?,
                    status: "ok".into(),
                    backend: "interpreter_complex_f64".into(),
                    requested_mode: mode.into(),
                    requested_precision_bits: precision_bits,
                    achieved_precision_bits: Some(53),
                    enclosure: None,
                    reason: None,
                }
            }
            Err(error) => PyEvaluationResult {
                value: py.None(),
                status: "unsupported".into(),
                backend: "none".into(),
                requested_mode: mode.into(),
                requested_precision_bits: precision_bits,
                achieved_precision_bits: None,
                enclosure: None,
                reason: Some(error.reason.agent_code().to_owned()),
            },
        });
    }
    let mut exact = std::collections::HashMap::new();
    let mut exact_possible = true;
    for (key, value) in bindings.iter() {
        let var = extract_expr_in(&key, &expr.pool, "evaluate", "a binding key")?;
        match exact_binding(&value) {
            Ok(v) => {
                exact.insert(var.id, v);
            }
            Err(_) => {
                exact_possible = false;
                break;
            }
        }
    }
    if mode == "exact" && !exact_possible {
        // `exact` is the *partial* map the loop built before it gave up, so
        // running exact mode against it reported `E-EVAL-001`, an unbound
        // symbol — for a symbol the caller had bound. The binding is what
        // exact mode cannot take, and `E-EVAL-002` is the code for that.
        return Ok(PyEvaluationResult {
            value: py.None(),
            status: "unsupported".into(),
            backend: "none".into(),
            requested_mode: mode.into(),
            requested_precision_bits: precision_bits,
            achieved_precision_bits: None,
            enclosure: None,
            reason: Some("E-EVAL-002".to_owned()),
        });
    }
    if mode == "exact" || (mode == "auto" && exact_possible) {
        let exact = &exact;
        let result = py.detach(|| core_eval_exact_rational(id, pool_ref, exact));
        return Ok(match result {
            Ok(value) => {
                let fraction = bigint::fraction_to_py(py, value.numer(), value.denom())?;
                PyEvaluationResult {
                    value: fraction,
                    status: "ok".into(),
                    backend: "exact_rational".into(),
                    requested_mode: mode.into(),
                    requested_precision_bits: precision_bits,
                    achieved_precision_bits: None,
                    enclosure: None,
                    reason: None,
                }
            }
            Err(error) => PyEvaluationResult {
                value: py.None(),
                status: "unsupported".into(),
                backend: "none".into(),
                requested_mode: mode.into(),
                requested_precision_bits: precision_bits,
                achieved_precision_bits: None,
                enclosure: None,
                reason: Some(error.reason.agent_code().to_owned()),
            },
        });
    }
    let mut env = std::collections::HashMap::new();
    for (key, value) in bindings.iter() {
        let var = extract_expr_in(&key, &expr.pool, "evaluate", "a binding key")?;
        env.insert(var.id, value.extract::<f64>()?);
    }
    let env = &env;
    let result = py.detach(|| core_eval_f64(id, pool_ref, env));
    Ok(match result {
        Ok(value) => PyEvaluationResult {
            value: value.into_py_any(py)?,
            status: "ok".into(),
            backend: "interpreter_f64".into(),
            requested_mode: mode.into(),
            requested_precision_bits: precision_bits,
            achieved_precision_bits: Some(53),
            enclosure: None,
            reason: None,
        },
        Err(error) => PyEvaluationResult {
            value: py.None(),
            status: "unsupported".into(),
            backend: "none".into(),
            requested_mode: mode.into(),
            requested_precision_bits: precision_bits,
            achieved_precision_bits: None,
            enclosure: None,
            reason: Some(error.reason.code().to_owned()),
        },
    })
}

// ---------------------------------------------------------------------------
// Phase 23 — Parallel simplification
// ---------------------------------------------------------------------------

/// Simplify an expression using a recursive fork-join traversal.
///
/// Requires the ``parallel`` feature at build time; without it this falls back
/// to sequential :func:`simplify`, so the call is always available. Check
/// ``alkahest.capabilities()["features"]["parallel"]`` to tell which you have.
///
/// Fork-join keeps each subtree on one worker, which suits **wide** expressions
/// — a large sum or product of independent terms. For deep, narrow expressions
/// prefer :func:`simplify_redex`, or let :func:`simplify_auto` choose.
///
/// The result matches :func:`simplify` exactly. The derivation log may vary in
/// order between runs, because two workers can reach the same node
/// concurrently; :func:`simplify_redex` does not have that property.
#[pyfunction]
#[pyo3(name = "simplify_par")]
fn py_simplify_par(py: Python<'_>, expr: PyRef<PyExpr>) -> PyResult<PyDerivedResult> {
    let pool_ref = expr.pool.borrow(py);
    guard_simplify_depth(&pool_ref.inner, expr.id)?;
    // Bind out of the `PyRef` first: it carries a `Python` marker and so is
    // not `Sync`, but the pool and id themselves are safe to send.
    #[cfg(feature = "parallel")]
    let result = {
        let (id, pool) = (expr.id, &pool_ref.inner);
        py.detach(|| alkahest_core::simplify_par(id, pool))
    };
    #[cfg(not(feature = "parallel"))]
    let result = alkahest_core::simplify(expr.id, &pool_ref.inner);
    drop(pool_ref);
    Ok(make_derived_result(
        py,
        result,
        expr.pool.clone_ref(py),
        None,
    ))
}

/// Simplify an expression by scheduling independent rewrites level by level.
///
/// Requires the ``parallel`` feature at build time; without it this falls back
/// to sequential :func:`simplify`, so the call is always available.
///
/// Nodes are bucketed by height, so every node at a given height is rewritten
/// concurrently regardless of its type. That suits **deep** expressions, where
/// :func:`simplify_par` finds no wide node to fork on and ends up running
/// essentially sequentially. It also visits each node exactly once, so unlike
/// :func:`simplify_par` the derivation log is **deterministic** — identical
/// across runs and across CPU counts.
///
/// The result matches :func:`simplify` exactly.
#[pyfunction]
#[pyo3(name = "simplify_redex")]
fn py_simplify_redex(py: Python<'_>, expr: PyRef<PyExpr>) -> PyResult<PyDerivedResult> {
    let pool_ref = expr.pool.borrow(py);
    guard_simplify_depth(&pool_ref.inner, expr.id)?;
    // Bind out of the `PyRef` first: it carries a `Python` marker and so is
    // not `Sync`, but the pool and id themselves are safe to send.
    #[cfg(feature = "parallel")]
    let result = {
        let (id, pool) = (expr.id, &pool_ref.inner);
        py.detach(|| alkahest_core::simplify_redex(id, pool))
    };
    #[cfg(not(feature = "parallel"))]
    let result = alkahest_core::simplify(expr.id, &pool_ref.inner);
    drop(pool_ref);
    Ok(make_derived_result(
        py,
        result,
        expr.pool.clone_ref(py),
        None,
    ))
}

/// Simplify in parallel, choosing the strategy from the expression's shape.
///
/// Requires the ``parallel`` feature at build time; without it this falls back
/// to sequential :func:`simplify`, so the call is always available.
///
/// Dispatches to :func:`simplify_par` for wide expressions when enough CPU
/// cores are available, and to :func:`simplify_redex` otherwise. Use
/// :func:`simplify_strategy` to see which it would pick without running it.
///
/// This is the one to reach for if you do not want to think about shape. The
/// result matches :func:`simplify` exactly.
#[pyfunction]
#[pyo3(name = "simplify_auto")]
fn py_simplify_auto(py: Python<'_>, expr: PyRef<PyExpr>) -> PyResult<PyDerivedResult> {
    let pool_ref = expr.pool.borrow(py);
    guard_simplify_depth(&pool_ref.inner, expr.id)?;
    // Bind out of the `PyRef` first: it carries a `Python` marker and so is
    // not `Sync`, but the pool and id themselves are safe to send.
    #[cfg(feature = "parallel")]
    let result = {
        let (id, pool) = (expr.id, &pool_ref.inner);
        py.detach(|| {
            alkahest_core::simplify_domain_passes(alkahest_core::simplify_auto(id, pool), pool)
        })
    };
    #[cfg(not(feature = "parallel"))]
    let result = alkahest_core::simplify_full(expr.id, &pool_ref.inner);
    drop(pool_ref);
    reject_division_by_zero(py, &expr, result.value)?;
    Ok(make_derived_result(
        py,
        result,
        expr.pool.clone_ref(py),
        None,
    ))
}

/// Report which strategy :func:`simplify_auto` would use for ``expr``.
///
/// Returns ``"fork_join"`` (:func:`simplify_par`), ``"level_scheduled"``
/// (:func:`simplify_redex`), or ``"sequential"`` when the extension was built
/// without the ``parallel`` feature and both parallel entry points fall back to
/// :func:`simplify`.
///
/// The answer depends on the number of worker threads available as well as the
/// expression, so it can differ between machines.
#[pyfunction]
#[pyo3(name = "simplify_strategy")]
fn py_simplify_strategy(py: Python<'_>, expr: PyRef<PyExpr>) -> PyResult<String> {
    // Outside the `cfg`s on purpose. `choose_strategy` is iterative and could
    // answer for any depth, but this reports what `simplify_auto` *would* do,
    // and an answer for an expression `simplify_auto` will refuse is not one
    // worth having. Guarding both branches identically also keeps the two
    // builds from disagreeing about which inputs are answerable.
    guard_simplify_depth(&expr.pool.borrow(py).inner, expr.id)?;
    #[cfg(feature = "parallel")]
    {
        let pool_ref = expr.pool.borrow(py);
        let strategy = alkahest_core::choose_strategy(expr.id, &pool_ref.inner);
        Ok(match strategy {
            alkahest_core::Strategy::ForkJoin => "fork_join".to_string(),
            alkahest_core::Strategy::LevelScheduled => "level_scheduled".to_string(),
        })
    }
    #[cfg(not(feature = "parallel"))]
    {
        Ok("sequential".to_string())
    }
}

// ---------------------------------------------------------------------------
// Phase 24 — Horner-form code emission
// ---------------------------------------------------------------------------

/// Convert a polynomial expression to Horner form.
///
/// With a single variable, `expr` must be a univariate polynomial in `var`
/// with integer coefficients; the result is `a₀ + x*(a₁ + x*(…))`.
///
/// With a list or tuple of variables, or `None` (every free symbol), `expr`
/// is a multivariate polynomial and the result is a nested Horner scheme:
/// the variable occurring in the most terms is factored out first, ties going
/// to the one listed first. Coefficients may be rationals, floats, constants
/// or other symbols (parameters).
#[pyfunction]
#[pyo3(name = "horner", signature = (expr, var = None))]
fn py_horner(
    py: Python<'_>,
    expr: PyRef<PyExpr>,
    var: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyExpr> {
    let pool_py = expr.pool.clone_ref(py);
    let to_value_err = |e: alkahest_core::poly::ConversionError| {
        pyo3::exceptions::PyValueError::new_err(e.to_string())
    };
    let result = match var {
        Some(v) if v.is_instance_of::<PyExpr>() => {
            let v: PyRef<PyExpr> = v.extract()?;
            same_pool!("horner"; expr, v);
            let pool = pool_py.borrow(py);
            guard_depth(&pool.inner, expr.id)?;
            core_horner(expr.id, v.id, &pool.inner).map_err(to_value_err)?
        }
        _ => {
            let vars: Vec<ExprId> = match var {
                None => Vec::new(),
                Some(v) if v.is_instance_of::<PyList>() || v.is_instance_of::<PyTuple>() => v
                    .try_iter()?
                    .map(|item| Ok(extract_expr_in(&item?, &pool_py, "horner", "a variable")?.id))
                    .collect::<PyResult<_>>()?,
                Some(_) => {
                    return Err(PyTypeError::new_err(
                        "horner(expr, var): var must be an Expr, a list/tuple of Expr, or None",
                    ))
                }
            };
            let pool = pool_py.borrow(py);
            guard_depth(&pool.inner, expr.id)?;
            alkahest_core::horner_multivariate(expr.id, &vars, &pool.inner).map_err(to_value_err)?
        }
    };
    Ok(PyExpr {
        id: result,
        pool: pool_py,
    })
}

/// Emit a C function that evaluates the Horner form of a polynomial.
///
/// Returns a `str` containing a complete C function definition.
///
/// Parameters
/// ----------
/// expr : Expr
///     A univariate polynomial in `var`.
/// var : Expr or list[Expr]
///     The polynomial variable. `emit_c` only supports univariate
///     polynomials, so a list/tuple is accepted as a convenience but must
///     contain exactly one `Expr` (e.g. `[x]` is equivalent to `x`).
/// var_name : str
///     The C variable name (default ``"x"``).
/// fn_name : str
///     The C function name (default ``"eval_poly"``).
#[pyfunction]
#[pyo3(name = "emit_c")]
#[pyo3(signature = (expr, var, var_name="x", fn_name="eval_poly"))]
fn py_emit_c(
    py: Python<'_>,
    expr: PyRef<PyExpr>,
    var: &Bound<'_, PyAny>,
    var_name: &str,
    fn_name: &str,
) -> PyResult<String> {
    let var_id = extract_univariate_var(&expr, var)?;
    let pool = expr.pool.borrow(py);
    guard_depth(&pool.inner, expr.id)?;
    core_emit_horner_c(expr.id, var_id, var_name, fn_name, &pool.inner)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
}

/// Extract a single `Expr`'s id from `var`, which may be an `Expr` directly
/// or a one-element `list`/`tuple` containing an `Expr` (a common but
/// incorrect guess for APIs that expect a single variable).
fn extract_univariate_var(expr: &PyExpr, var: &Bound<'_, PyAny>) -> PyResult<ExprId> {
    if let Ok(e) = var.extract::<PyRef<PyExpr>>() {
        same_pool!("emit_c"; expr, e);
        return Ok(e.id);
    }
    if let Ok(seq) = var.extract::<Vec<PyRef<PyExpr>>>() {
        same_pool!("emit_c"; expr, seq);
        return match seq.len() {
            1 => Ok(seq[0].id),
            n => Err(PyTypeError::new_err(format!(
                "var must be a single Expr (or a one-element list/tuple); \
                 got a sequence of length {n}. emit_c only supports univariate \
                 polynomials."
            ))),
        };
    }
    Err(PyTypeError::new_err(
        "var must be an Expr (the polynomial variable), or a one-element \
         list/tuple containing one, e.g. emit_c(expr, x) or emit_c(expr, [x])",
    ))
}

// ---------------------------------------------------------------------------
// Transcendental C emission — general expression DAG walker
// ---------------------------------------------------------------------------

/// `E-CODEGEN-*` refusals surface as `AlkahestError` (a `ValueError`
/// subclass, so existing `except ValueError` callers keep working).
fn emit_c_error_to_py(e: alkahest_core::EmitCError) -> PyErr {
    Python::attach(|py| {
        let exc_type = py.get_type::<PyAlkahestError>();
        make_structured_err(py, &exc_type, &e)
    })
}

/// Emit a C function that evaluates a symbolic expression including
/// transcendental functions.
///
/// Unlike :func:`emit_c` (which is restricted to univariate polynomials and
/// uses Horner form), ``emit_c_expr`` supports arbitrary expressions including
/// ``sin``, ``cos``, ``exp``, ``log``, ``sqrt``, ``tan``, ``atan2``, ``erf``,
/// ``floor``, ``ceil``, and more.  The emitted code requires ``#include <math.h>``
/// and is ISO C99.
///
/// Every sub-expression used more than once is computed once into a
/// ``const double`` temporary; ``x**2`` … ``x**4``, ``x**-1`` and half-integer
/// powers are strength-reduced to products, divisions and one ``sqrt``.
/// ``pi`` (unless listed in *vars*) and ``exp(1)`` are emitted as the nearest
/// ``double``; rationals as the correctly rounded ``double``.
///
/// Supported functions: ``sin cos tan asin acos atan sinh cosh tanh asinh
/// acosh atanh exp log sqrt abs erf erfc gamma floor ceil round atan2 min
/// max`` (C99 ``<math.h>``), ``sign`` / ``heaviside`` / ``Piecewise`` (as
/// ternaries, with the interpreter's values at 0), and ``lambert_w`` through
/// an emitted ``static`` helper (relative error ≤ 1e-15 for
/// ``x ≥ -1/e + 1e-3``; guarded by ``#ifndef`` so several emitted functions can
/// share a file).
///
/// Special functions lower to ``static`` ISO C99 helpers emitted ahead of the
/// function (only the ones the expression calls; no POSIX ``jn``/``yn``, no
/// complex type): ``bessel_j``/``bessel_y``/``bessel_i``/``bessel_k`` of
/// **integer** order ``|n| ≤ 10000`` (``bessel_j0``/``bessel_j1`` too),
/// ``digamma``, ``trigamma``, ``polygamma`` of order 0 or 1, ``dilog`` (real,
/// ``x ≤ 1``), complete ``EllipticK``/``EllipticE`` (parameter ``m = k²``),
/// ``fresnels``/``fresnelc`` (``π/2`` normalisation), and ``Ei``, ``li``,
/// ``Si``, ``Ci``, ``Shi``, ``Chi``.  Each helper is tested against mpmath to
/// about 1e-15 relative error (absolute near a zero of the function) over its
/// documented domain, listed in the comment above it in the emitted source;
/// outside the real domain it returns ``NAN`` or the function's infinity.
/// A Bessel order that is a symbol (not a literal) must be an integer when the
/// C runs, else the result is ``NAN``.
///
/// Parameters
/// ----------
/// expr : Expr
///     The symbolic expression to compile.
/// vars : Expr | list[Expr]
///     The symbolic variables (in argument order).  A single ``Expr`` is treated
///     as a one-element list.
/// var_names : str | list[str], optional
///     C parameter names for each variable.  If omitted, defaults to the
///     symbolic name of each variable, made a valid C identifier that
///     collides with no ``<math.h>`` name or name the emitted code uses
///     (``out`` becomes ``out_1``; a variable called ``pi`` is ``pi``).
///     Must have the same length as *vars*.
/// fn_name : str, optional
///     The C function name (default ``"f"``).
///
/// Returns
/// -------
/// str
///     A complete C function definition.
///
/// Raises
/// ------
/// AlkahestError
///     A ``ValueError`` subclass.  ``E-CODEGEN-001``: a function with no C
///     lowering (``diracdelta``, Airy, ``zeta``, ``polylog``, ``hyper``,
///     spherical Bessel, incomplete elliptic integrals, a Bessel function of a
///     literal non-integer order, ``polygamma`` of order > 1, a user function;
///     the message names it).  ``E-CODEGEN-002``: a node with no straight-line C
///     form (``O(x)``, quantifiers, root sums).  ``E-CODEGEN-003``: a free
///     symbol not listed in *vars*.
///
/// Examples
/// --------
/// >>> from alkahest import pool, sin, emit_c_expr
/// >>> p = pool(); x = p.symbol("x")
/// >>> print(emit_c_expr(sin(x) + x**2, x))
/// double f(double x) {
///     return (sin(x) + (x * x));
/// }
#[pyfunction]
#[pyo3(name = "emit_c_expr")]
#[pyo3(signature = (expr, vars, var_names=None, fn_name="f"))]
fn py_emit_c_expr(
    py: Python<'_>,
    expr: PyRef<PyExpr>,
    vars: &Bound<'_, PyAny>,
    var_names: Option<&Bound<'_, PyAny>>,
    fn_name: &str,
) -> PyResult<String> {
    // Collect variable ExprIds.
    let var_ids: Vec<ExprId> = if let Ok(e) = vars.extract::<PyRef<PyExpr>>() {
        same_pool!("emit_c_expr"; expr, e);
        vec![e.id]
    } else if let Ok(seq) = vars.extract::<Vec<PyRef<PyExpr>>>() {
        same_pool!("emit_c_expr"; expr, seq);
        seq.iter().map(|e| e.id).collect()
    } else {
        return Err(PyTypeError::new_err(
            "vars must be an Expr or a list of Expr",
        ));
    };

    // Collect (or derive) C parameter names.
    let pool_guard = expr.pool.borrow(py);
    guard_depth(&pool_guard.inner, expr.id)?;
    let c_names: Vec<String> = if let Some(names_obj) = var_names {
        if let Ok(s) = names_obj.extract::<String>() {
            vec![s]
        } else if let Ok(seq) = names_obj.extract::<Vec<String>>() {
            seq
        } else {
            return Err(PyTypeError::new_err(
                "var_names must be a str or list of str",
            ));
        }
    } else {
        // Default: each variable's display name as a collision-free C
        // identifier (a user `pi` is `pi`, not `pi` + the kernel's marker).
        alkahest_core::horner::c_param_names(&var_ids, fn_name, &pool_guard.inner)
    };

    if var_ids.len() != c_names.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "vars and var_names must have the same length (got {} and {})",
            var_ids.len(),
            c_names.len()
        )));
    }

    let name_refs: Vec<&str> = c_names.iter().map(String::as_str).collect();
    core_emit_expr_c(expr.id, &var_ids, &name_refs, fn_name, &pool_guard.inner)
        .map_err(emit_c_error_to_py)
}

/// Emit a C function that writes multiple symbolic expressions into an output
/// array.
///
/// Computes ``len(exprs)`` values and writes them to ``double *out``:
///
/// .. code-block:: c
///
///    void fn_name(double x, double y, …, double *out);
///    /* out[0] = exprs[0], out[1] = exprs[1], … */
///
/// All expressions share the same input variables and the same ``<math.h>``
/// support as :func:`emit_c_expr`.  Common sub-expressions are shared across
/// **all** outputs, so a gradient and Hessian emitted together reuse the
/// price's ``log``, ``sqrt`` and ``erf`` calls rather than recomputing them.
///
/// Parameters
/// ----------
/// exprs : list[Expr]
///     The symbolic expressions to evaluate (one per output component).
/// vars : Expr | list[Expr]
///     The symbolic variables (in argument order).
/// var_names : str | list[str], optional
///     C parameter names for each variable.  Defaults to the symbolic names,
///     made valid, collision-free C identifiers as for :func:`emit_c_expr`.
/// fn_name : str, optional
///     The C function name (default ``"eval_vec"``).
///
/// Returns
/// -------
/// str
///     A complete C function definition with a ``void`` return type.
///
/// Raises
/// ------
/// AlkahestError
///     ``E-CODEGEN-001`` … ``E-CODEGEN-003``, as for :func:`emit_c_expr`.
///     ``ValueError`` for an empty *exprs*.
///
/// Examples
/// --------
/// >>> from alkahest import pool, sin, cos, emit_c_vec
/// >>> p = pool(); x = p.symbol("x")
/// >>> print(emit_c_vec([sin(x), cos(x)], x))
/// void eval_vec(double x, double *out) {
///     out[0] = sin(x);
///     out[1] = cos(x);
/// }
#[pyfunction]
#[pyo3(name = "emit_c_vec")]
#[pyo3(signature = (exprs, vars, var_names=None, fn_name="eval_vec"))]
fn py_emit_c_vec(
    py: Python<'_>,
    exprs: Vec<PyRef<PyExpr>>,
    vars: &Bound<'_, PyAny>,
    var_names: Option<&Bound<'_, PyAny>>,
    fn_name: &str,
) -> PyResult<String> {
    same_pool!("emit_c_vec"; exprs);
    if exprs.is_empty() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "emit_c_vec requires at least one expression",
        ));
    }

    // All exprs must share the same pool; use the first one.
    let pool_guard = exprs[0].pool.borrow(py);
    let expr_ids: Vec<ExprId> = exprs.iter().map(|e| e.id).collect();
    alkahest_core::check_expr_depths(&pool_guard.inner, &expr_ids).map_err(depth_error_to_py)?;

    // Collect variable ExprIds.
    let var_ids: Vec<ExprId> = if let Ok(e) = vars.extract::<PyRef<PyExpr>>() {
        same_pool!("emit_c_vec"; exprs, e);
        vec![e.id]
    } else if let Ok(seq) = vars.extract::<Vec<PyRef<PyExpr>>>() {
        same_pool!("emit_c_vec"; exprs, seq);
        seq.iter().map(|e| e.id).collect()
    } else {
        return Err(PyTypeError::new_err(
            "vars must be an Expr or a list of Expr",
        ));
    };

    // Collect (or derive) C parameter names.
    let c_names: Vec<String> = if let Some(names_obj) = var_names {
        if let Ok(s) = names_obj.extract::<String>() {
            vec![s]
        } else if let Ok(seq) = names_obj.extract::<Vec<String>>() {
            seq
        } else {
            return Err(PyTypeError::new_err(
                "var_names must be a str or list of str",
            ));
        }
    } else {
        alkahest_core::horner::c_param_names(&var_ids, fn_name, &pool_guard.inner)
    };

    if var_ids.len() != c_names.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "vars and var_names must have the same length (got {} and {})",
            var_ids.len(),
            c_names.len()
        )));
    }

    let name_refs: Vec<&str> = c_names.iter().map(String::as_str).collect();
    core_emit_expr_c_vec(&expr_ids, &var_ids, &name_refs, fn_name, &pool_guard.inner)
        .map_err(emit_c_error_to_py)
}

// Phase 25 — NumPy / batch evaluation: call_batch_raw is merged into PyCompiledFn above.

// ---------------------------------------------------------------------------
// Phase 26 — collect_like_terms
// ---------------------------------------------------------------------------

/// Collect like terms in an expression: `2*x + 3*x → 5*x`.
///
/// Runs the `SubSelf` (collect_add_terms) and `ConstFold` rewrite rules
/// on `expr`.  This is a post-expansion pass — call after
/// `simplify_expanded` if you want full polynomial simplification.
#[pyfunction]
#[pyo3(name = "collect_like_terms")]
fn py_collect_like_terms(py: Python<'_>, expr: PyRef<PyExpr>) -> PyResult<PyDerivedResult> {
    use alkahest_core::{rules_for_config, simplify_with};
    let pool_py = expr.pool.clone_ref(py);
    let derived = {
        let pool = pool_py.borrow(py);
        guard_simplify_depth(&pool.inner, expr.id)?;
        let rules = rules_for_config(&SimplifyConfig::default());
        simplify_with(expr.id, &pool.inner, &rules, SimplifyConfig::default())
    };
    Ok(make_derived_result(py, derived, pool_py, None))
}

// ---------------------------------------------------------------------------
// V3-2 — Non-commutative Pauli / Clifford simplification helpers
// ---------------------------------------------------------------------------

/// Simplify with default arithmetic rules plus the Pauli product table on ``sx``, ``sy``, ``sz``.
#[pyfunction]
#[pyo3(name = "simplify_pauli")]
fn py_simplify_pauli(py: Python<'_>, expr: PyRef<PyExpr>) -> PyResult<PyDerivedResult> {
    use alkahest_core::algebra::noncommutative::pauli_product_rules;
    use alkahest_core::{rules_for_config, simplify_with};
    let pool_py = expr.pool.clone_ref(py);
    let derived = {
        let pool = pool_py.borrow(py);
        guard_simplify_depth(&pool.inner, expr.id)?;
        if pool.inner.is_mult_commutative(expr.id) {
            let mut rules = rules_for_config(&SimplifyConfig::default());
            rules.extend(pauli_product_rules());
            simplify_with(expr.id, &pool.inner, &rules, SimplifyConfig::default())
        } else {
            // Full Pauli algebra over expanded words (G10c): σᵢ² = 1,
            // σᵢσⱼ = iεᵢⱼₖσₖ, products and powers distributed first.
            // The word expansion recurses, so this path keeps the plain
            // depth ceiling rather than the lifted simplify one.
            alkahest_core::check_expr_depth(&pool.inner, expr.id).map_err(depth_error_to_py)?;
            let after = noncommutative::pauli_reduce(&pool.inner, expr.id)?;
            let mut log = alkahest_core::DerivationLog::new();
            if after != expr.id {
                log.push(RewriteStep::simple("pauli_algebra", expr.id, after));
            }
            alkahest_core::DerivedExpr::with_log(after, log)
        }
    };
    Ok(make_derived_result(py, derived, pool_py, None))
}

/// Simplify with default rules plus orthogonal Clifford anticommutation on ``cliff_e1``, ``cliff_e2``.
#[pyfunction]
#[pyo3(name = "simplify_clifford_orthogonal")]
fn py_simplify_clifford_orthogonal(
    py: Python<'_>,
    expr: PyRef<PyExpr>,
) -> PyResult<PyDerivedResult> {
    use alkahest_core::algebra::noncommutative::clifford_orthogonal_rules;
    use alkahest_core::{rules_for_config, simplify_with};
    let pool_py = expr.pool.clone_ref(py);
    let derived = {
        let pool = pool_py.borrow(py);
        guard_simplify_depth(&pool.inner, expr.id)?;
        let mut rules = rules_for_config(&SimplifyConfig::default());
        rules.extend(clifford_orthogonal_rules());
        simplify_with(expr.id, &pool.inner, &rules, SimplifyConfig::default())
    };
    Ok(make_derived_result(py, derived, pool_py, None))
}

// ---------------------------------------------------------------------------
// Phase 27 — poly_normal
// ---------------------------------------------------------------------------

/// Normalize a polynomial expression to canonical sum-of-products form.
///
/// Converts `expr` to a [`MultiPoly`] (expanding all products, collecting
/// like terms) then converts back to a symbolic expression.  The result is
/// in sorted monomial order.
///
/// Returns `ValueError` if `expr` is not a polynomial in `vars`.
///
/// Example::
///
///     poly_normal((x+1)*(x-1), [x])  →  Expr for x² - 1
#[pyfunction]
#[pyo3(name = "poly_normal")]
fn py_poly_normal(
    py: Python<'_>,
    expr: PyRef<PyExpr>,
    vars: Vec<PyRef<PyExpr>>,
) -> PyResult<PyExpr> {
    same_pool!("poly_normal"; expr, vars);
    let pool_py = expr.pool.clone_ref(py);
    let var_ids: Vec<ExprId> = vars.iter().map(|v| v.id).collect();
    let result = {
        let pool = pool_py.borrow(py);
        guard_depth(&pool.inner, expr.id)?;
        core_poly_normal(expr.id, var_ids, &pool.inner).map_err(conv_error_to_py)?
    };
    Ok(PyExpr {
        id: result,
        pool: pool_py,
    })
}

/// Private backend of :func:`alkahest.factor`: *expr* over a common
/// denominator, numerator and denominator each factored over ℤ, returned as
/// one product ``c · Π pᵢ^eᵢ · Π qⱼ^(−fⱼ)``.
///
/// Sub-expressions that are not polynomial in *vars* (``sin(x)``, a symbol
/// not listed, ``x**n``) are opaque generators, exactly as in :func:`cancel`.
/// A float coefficient is refused (``E-POLY-*``) rather than factored as if it
/// were exact.
#[pyfunction]
#[pyo3(name = "_factor_expr", signature = (expr, vars=None))]
fn py_factor_expr(
    py: Python<'_>,
    expr: PyRef<PyExpr>,
    vars: Option<Vec<PyRef<PyExpr>>>,
) -> PyResult<PyExpr> {
    same_pool!("factor"; expr, vars);
    let pool_py = expr.pool.clone_ref(py);
    let id = {
        let pool = pool_py.borrow(py);
        guard_depth(&pool.inner, expr.id)?;
        let var_ids: Vec<ExprId> = match vars {
            Some(v) => v.iter().map(|v| v.id).collect(),
            None => alkahest_core::collect_free_vars(expr.id, &pool.inner),
        };
        let (e, p) = (expr.id, &pool.inner);
        let rf = py
            .detach(move || alkahest_core::poly::rational_function_of(e, var_ids, p))
            .map_err(conv_error_to_py)?;
        if rf.numer.is_zero() {
            p.integer(0i32)
        } else {
            let (numer, denom) = (&rf.numer, &rf.denom);
            let nf = py.detach(|| numer.factor_z()).map_err(factor_error_to_py)?;
            let df = py.detach(|| denom.factor_z()).map_err(factor_error_to_py)?;
            let unit = rug::Rational::from((nf.unit.clone(), df.unit.clone()));
            let mut parts: Vec<ExprId> = Vec::new();
            if unit != 1 {
                let (n, d) = unit.into_numer_denom();
                parts.push(if d == 1 {
                    p.integer(n)
                } else {
                    p.rational(n, d)
                });
            }
            for (f, k) in &nf.factors {
                let b = f.to_expr(p);
                parts.push(if *k == 1 { b } else { p.pow(b, p.integer(*k)) });
            }
            for (f, k) in &df.factors {
                let b = f.to_expr(p);
                parts.push(p.pow(b, p.integer(-i64::from(*k))));
            }
            match parts.len() {
                0 => p.integer(1i32),
                1 => parts[0],
                _ => p.mul(parts),
            }
        }
    };
    Ok(PyExpr { id, pool: pool_py })
}

/// Cancel common polynomial factors in a rational expression.
///
/// Combines an expression built from ``+``, ``-``, ``*``, ``/`` and integer
/// powers of polynomials in *vars* over a common denominator, then divides the
/// numerator and denominator by their polynomial GCD.  Any sub-expression that
/// is not a polynomial in *vars* (a function call like ``sin(x)``, a symbol not
/// listed in *vars*, or a base with a symbolic exponent) is treated as an
/// opaque generator.
///
/// If *vars* is omitted, free symbols of *expr* are used.
///
/// Examples::
///
///     cancel((x**2 - 1) / (x - 1), [x])   # -> x + 1
///     cancel((x**2 - 1) / (x - 1))        # vars inferred
///     cancel(1/x + 1/(x + 1), [x])         # -> (2*x + 1) / (x**2 + x)
///     cancel(x / x, [x])                   # -> 1
///
/// Limitations: generators are matched structurally (``sin(x)`` and
/// ``sin(2*x/2)`` are distinct), and bases raised to symbolic exponents are
/// opaque as a whole.
#[pyfunction]
#[pyo3(name = "cancel", signature = (expr, vars=None))]
fn py_cancel(
    py: Python<'_>,
    expr: PyRef<PyExpr>,
    vars: Option<Vec<PyRef<PyExpr>>>,
) -> PyResult<PyExpr> {
    same_pool!("cancel"; expr, vars);
    let pool_py = expr.pool.clone_ref(py);
    let result = {
        let pool = pool_py.borrow(py);
        guard_depth(&pool.inner, expr.id)?;
        let var_ids: Vec<ExprId> = match vars {
            Some(v) => v.iter().map(|v| v.id).collect(),
            None => alkahest_core::collect_free_vars(expr.id, &pool.inner),
        };
        // GIL released for the core call; see `py_integrate`.
        let (id, pool) = (expr.id, &pool.inner);
        py.detach(move || {
            alkahest_core::budget::clear_trip();
            core_cancel(id, var_ids, pool)
        })
        .map_err(cancel_error_to_py)?
    };
    Ok(PyExpr {
        id: result,
        pool: pool_py,
    })
}

/// Combine a rational expression over a single common denominator.
///
/// Behaves like :func:`cancel` (the numerator/denominator GCD is divided out by
/// the underlying rational-function constructor); provided as a companion name
/// for callers that want the explicit "put over a common denominator" intent.
///
/// If *vars* is omitted, free symbols of *expr* are used.
///
/// Example::
///
///     together(1/x + 1/(x + 1), [x])   # -> (2*x + 1) / (x**2 + x)
#[pyfunction]
#[pyo3(name = "together", signature = (expr, vars=None))]
fn py_together(
    py: Python<'_>,
    expr: PyRef<PyExpr>,
    vars: Option<Vec<PyRef<PyExpr>>>,
) -> PyResult<PyExpr> {
    same_pool!("together"; expr, vars);
    let pool_py = expr.pool.clone_ref(py);
    let result = {
        let pool = pool_py.borrow(py);
        guard_depth(&pool.inner, expr.id)?;
        let var_ids: Vec<ExprId> = match vars {
            Some(v) => v.iter().map(|v| v.id).collect(),
            None => alkahest_core::collect_free_vars(expr.id, &pool.inner),
        };
        // GIL released for the core call; see `py_integrate`.
        let (id, pool) = (expr.id, &pool.inner);
        py.detach(move || {
            alkahest_core::budget::clear_trip();
            core_together(id, var_ids, pool)
        })
        .map_err(cancel_error_to_py)?
    };
    Ok(PyExpr {
        id: result,
        pool: pool_py,
    })
}

// ---------------------------------------------------------------------------
// V2-2 — Resultants and subresultant PRS
// ---------------------------------------------------------------------------

/// Compute the resultant of two polynomial expressions with respect to a
/// variable.
///
/// Both ``p`` and ``q`` must be polynomial expressions with integer
/// coefficients.  The returned expression is:
///
/// - An integer constant in the **univariate** case (only ``var`` appears).
/// - A polynomial in the remaining variables in the **multivariate** case
///   (``var`` has been eliminated).
///
/// The returned :class:`DerivedResult` carries a ``"Resultant"`` derivation
/// step tagged with the Lean 4 theorem
/// ``Polynomial.resultant_eq_zero_iff_common_root``.
///
/// Raises :class:`ResultantError` if either input is not a polynomial with
/// integer coefficients.
///
/// Example::
///
///     pool = ExprPool()
///     x = pool.symbol("x")
///     y = pool.symbol("y")
///     p = x**2 + y**2 - pool.integer(1)
///     q = y - x
///     r = resultant(p, q, y)
///     # r.value == 2*x^2 - 1
#[pyfunction]
#[pyo3(name = "resultant")]
fn py_resultant(
    py: Python<'_>,
    p: PyRef<PyExpr>,
    q: PyRef<PyExpr>,
    var: PyRef<PyExpr>,
) -> PyResult<PyDerivedResult> {
    same_pool!("resultant"; p, q, var);
    let pool_py = p.pool.clone_ref(py);
    let derived = {
        let pool = pool_py.borrow(py);
        alkahest_core::check_expr_depths(&pool.inner, &[p.id, q.id]).map_err(depth_error_to_py)?;
        core_resultant(p.id, q.id, var.id, &pool.inner).map_err(resultant_error_to_py)?
    };
    let value = derived.value;
    let mut result = make_derived_result(py, derived, pool_py, None);
    result.resultant_input = Some((p.id, q.id, var.id, value));
    Ok(result)
}

/// Compute the subresultant polynomial remainder sequence of two univariate
/// polynomials with integer coefficients.
///
/// Returns a Python ``list`` of :class:`Expr` objects ordered
/// ``[p, q, S₂, S₃, …, Sₖ]``.
///
/// Both polynomials must be **univariate** in ``var`` with integer
/// coefficients.  Multivariate inputs raise :class:`ResultantError`.
///
/// Example::
///
///     pool = ExprPool()
///     x = pool.symbol("x")
///     p = x**2 - pool.integer(1)
///     q = x - pool.integer(1)
///     prs = subresultant_prs(p, q, x)
///     # prs == [p, q, last_element]
#[pyfunction]
#[pyo3(name = "subresultant_prs")]
fn py_subresultant_prs(
    py: Python<'_>,
    p: PyRef<PyExpr>,
    q: PyRef<PyExpr>,
    var: PyRef<PyExpr>,
) -> PyResult<Vec<PyExpr>> {
    same_pool!("subresultant_prs"; p, q, var);
    let pool_py = p.pool.clone_ref(py);
    let derived = {
        let pool = pool_py.borrow(py);
        alkahest_core::check_expr_depths(&pool.inner, &[p.id, q.id]).map_err(depth_error_to_py)?;
        core_subresultant_prs(p.id, q.id, var.id, &pool.inner).map_err(resultant_error_to_py)?
    };

    let py_exprs: Vec<PyExpr> = derived
        .value
        .into_iter()
        .map(|id| PyExpr {
            id,
            pool: pool_py.clone_ref(py),
        })
        .collect();
    Ok(py_exprs)
}

// ---------------------------------------------------------------------------
// V2-4 — Real root isolation Python bindings
// ---------------------------------------------------------------------------

/// A closed rational interval `[lo, hi]` isolating exactly one real root.
///
/// For an exact rational root `r`, ``lo == hi == r``.
#[pyclass(name = "RootInterval", module = "alkahest")]
struct PyRootInterval {
    inner: CoreRootInterval,
}

#[pymethods]
impl PyRootInterval {
    /// Lower bound as a float (may be slightly inexact).
    #[getter]
    fn lo(&self) -> f64 {
        self.inner.lo_f64()
    }

    /// Upper bound as a float (may be slightly inexact).
    #[getter]
    fn hi(&self) -> f64 {
        self.inner.hi_f64()
    }

    /// Exact lower bound as ``(numerator_str, denominator_str)``.
    fn lo_exact(&self) -> (String, String) {
        self.inner.lo_exact()
    }

    /// Exact upper bound as ``(numerator_str, denominator_str)``.
    fn hi_exact(&self) -> (String, String) {
        self.inner.hi_exact()
    }

    fn __repr__(&self) -> String {
        let lo = self.inner.lo_f64();
        let hi = self.inner.hi_f64();
        if lo == hi {
            format!("RootInterval({lo})")
        } else {
            format!("RootInterval({lo}, {hi})")
        }
    }

    fn __str__(&self) -> String {
        self.__repr__()
    }

    /// Pickle support: the two endpoints as exact rationals.
    fn __reduce__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let helper = py
            .import("alkahest._pickle")?
            .getattr("_unpickle_root_interval")?;
        let lo = bigint::fraction_to_py(py, self.inner.lo.numer(), self.inner.lo.denom())?;
        let hi = bigint::fraction_to_py(py, self.inner.hi.numer(), self.inner.hi.denom())?;
        (helper, (lo, hi)).into_py_any(py)
    }

    /// Rebuild an interval pickled by `__reduce__`. Private.
    #[staticmethod]
    fn _from_pickle(lo: &Bound<'_, PyAny>, hi: &Bound<'_, PyAny>) -> PyResult<PyRootInterval> {
        let read = |v: &Bound<'_, PyAny>| -> PyResult<rug::Rational> {
            bigint::rational_from_py(v)?
                .ok_or_else(|| PyValueError::new_err("pickled RootInterval endpoint is not exact"))
        };
        let (lo, hi) = (read(lo)?, read(hi)?);
        if lo > hi {
            return Err(PyValueError::new_err("pickled RootInterval has lo > hi"));
        }
        Ok(PyRootInterval {
            inner: CoreRootInterval::new(lo, hi),
        })
    }
}

fn core_interval_to_py(iv: CoreRootInterval) -> PyRootInterval {
    PyRootInterval { inner: iv }
}

/// Isolate all real roots of a polynomial expression.
///
/// Returns a list of :class:`RootInterval` objects sorted by lower endpoint.
/// Each interval contains exactly one real root of the squarefree part of
/// ``poly``.  Repeated roots appear once each.
///
/// Parameters
/// ----------
/// poly : Expr
///     A univariate polynomial expression with integer coefficients.
/// var : Expr
///     The polynomial variable.
///
/// Returns
/// -------
/// list[RootInterval]
///
/// Raises
/// ------
/// RealRootError
///     If ``poly`` is not a polynomial with integer coefficients, or is the
///     zero polynomial.
///
/// Example::
///
///     pool = ExprPool()
///     x = pool.symbol("x")
///     roots = real_roots(x**2 - pool.integer(4), x)
///     # roots ≈ [RootInterval(-2.0, -2.0), RootInterval(2.0, 2.0)]
#[pyfunction]
#[pyo3(name = "real_roots")]
fn py_real_roots(
    py: Python<'_>,
    poly: PyRef<PyExpr>,
    var: PyRef<PyExpr>,
) -> PyResult<Vec<PyRootInterval>> {
    same_pool!("real_roots"; poly, var);
    let pool = poly.pool.borrow(py);
    guard_depth(&pool.inner, poly.id)?;
    let intervals =
        core_real_roots_symbolic(poly.id, var.id, &pool.inner).map_err(|e| match e {
            TryRealRootsError::Root(e) => real_root_error_to_py(e),
            TryRealRootsError::Budget(trip) => Python::attach(|py| {
                let exc_type = py.get_type::<PyBudgetExceededError>();
                make_structured_err(py, &exc_type, &trip)
            }),
        })?;
    Ok(intervals.into_iter().map(core_interval_to_py).collect())
}

/// The ``index``-th distinct root of the polynomial ``poly`` in ``var``, exactly.
///
/// ``solve`` returns these for irreducible factors of degree ≥ 3 that have no
/// radical form it uses (an irreducible quintic, a cubic with three real
/// roots, …); this function builds the same objects directly.
///
/// Roots are numbered in one fixed order: the **real roots in ascending
/// order**, then the **non-real roots by ascending real part**, ties broken by
/// ascending imaginary part (a conjugate pair is listed lower half-plane
/// first). Repeated roots count once.
///
/// Parameters
/// ----------
/// poly : Expr
///     A non-constant polynomial in ``var`` with rational coefficients.
/// var : Expr
///     The polynomial variable.
/// index : int
///     ``0 <= index < `` number of distinct roots.
///
/// Returns
/// -------
/// Expr
///     A rational number when the root is rational; otherwise
///     ``RootOf(f, k)``, where ``f`` is the irreducible factor of ``poly`` the
///     root belongs to and ``k`` its index among ``f``'s roots. A ``RootOf``
///     has no free symbols; it is a number to ``diff``, ``subs`` and
///     ``simplify``, and it evaluates with ``eval_expr`` (real roots),
///     ``evaluate(..., mode="complex")``, and to any precision with
///     ``interval_eval`` / ``evaluate(..., precision_bits=...)`` (real roots,
///     rigorous enclosures from FLINT's root isolation).
///
/// Raises
/// ------
/// SolverError
///     ``E-SOLVE-008`` when ``poly`` is not a non-constant polynomial in ``var``
///     over ℚ, or ``index`` is out of range.
///
/// Example::
///
///     pool = ExprPool()
///     x = pool.symbol("x")
///     r = root_of(x**3 - x - 1, x, 0)     # RootOf(x^3 - x - 1, 0)
///     eval_expr(r, {})                     # 1.3247179572447...
#[pyfunction]
#[pyo3(name = "root_of")]
fn py_root_of(
    py: Python<'_>,
    poly: PyRef<PyExpr>,
    var: PyRef<PyExpr>,
    index: usize,
) -> PyResult<PyExpr> {
    same_pool!("root_of"; poly, var);
    let pool = poly.pool.borrow(py);
    guard_depth(&pool.inner, poly.id)?;
    let (p, v, pool_ref) = (poly.id, var.id, &pool.inner);
    let id = py
        .detach(|| alkahest_core::poly::root_of::root_of(p, v, index, pool_ref))
        .map_err(|e| {
            let exc = py.get_type::<PySolverError>();
            make_structured_err(py, &exc, &e)
        })?;
    Ok(PyExpr {
        id,
        pool: poly.pool.clone_ref(py),
    })
}

/// Refine a :class:`RootInterval` to at least ``prec`` bits of precision.
///
/// Uses bisection with floating-point Horner evaluation.  For exact rational
/// roots (``lo == hi``), returns a zero-radius ball.
///
/// Parameters
/// ----------
/// poly : Expr
///     The same polynomial passed to :func:`real_roots`.
/// interval : RootInterval
///     One element of the list returned by :func:`real_roots`.
/// var : Expr
///     The polynomial variable.
/// prec : int
///     Desired precision in bits (minimum 53, clamped to ``max(53, prec)``).
///
/// Returns
/// -------
/// ArbBall
///     Rigorous floating-point ball containing the root.
///
/// Example::
///
///     pool = ExprPool()
///     x = pool.symbol("x")
///     ivs = real_roots(x**2 - pool.integer(2), x)
///     ball = refine_root(x**2 - pool.integer(2), ivs[1], x, 53)
///     # ball.mid ≈ 1.4142135623730951
#[pyfunction]
#[pyo3(name = "refine_root")]
fn py_refine_root(
    py: Python<'_>,
    poly: PyRef<PyExpr>,
    interval: PyRef<PyRootInterval>,
    var: PyRef<PyExpr>,
) -> PyResult<PyArbBall> {
    same_pool!("refine_root"; poly, var);
    let pool = poly.pool.borrow(py);
    guard_depth(&pool.inner, poly.id)?;
    let uni = UniPoly::from_symbolic(poly.id, var.id, &pool.inner)
        .map_err(|e| real_root_error_to_py(RealRootError::NotAPolynomial(e)))?;
    let ball = core_refine_root(&uni, &interval.inner, 53);
    Ok(PyArbBall { inner: ball })
}

/// Factor a dense univariate polynomial over :math:`\mathbb{F}_p` from ascending
/// integer coefficients (reduced mod ``p``).
///
/// ``p`` must be prime (``E-POLY-009`` otherwise) and the polynomial non-zero
/// mod ``p`` (``E-POLY-008``). The factors are monic; ``.unit`` is the leading
/// coefficient that restores the input. ``factor_list()`` is sorted by
/// ascending degree, then by the residues from the leading term down.
#[pyfunction]
#[pyo3(name = "factor_univariate_mod_p")]
fn py_factor_univariate_mod_p(coeffs: Vec<i64>, modulus: u64) -> PyResult<PyUniPolyFactorModP> {
    core_factor_univariate_mod_p_with_unit(&coeffs, modulus)
        .map(|(unit, inner)| PyUniPolyFactorModP { inner, unit })
        .map_err(factor_error_to_py)
}

// ---------------------------------------------------------------------------
// V2-3 — Sparse interpolation Python bindings
// ---------------------------------------------------------------------------

/// Recover a sparse univariate polynomial over ``F_p`` from black-box
/// evaluations using the Ben-Or/Tiwari (Prony-style) algorithm.
///
/// Parameters
/// ----------
/// eval : callable
///     Black-box oracle ``x ↦ f(x) mod p``.  Called with a single
///     ``int`` argument and must return an ``int``.
/// term_bound : int
///     Upper bound ``T`` on the number of nonzero terms.  Exactly
///     ``2·T`` oracle calls are made.
/// prime : int
///     Field characteristic ``p``.  Must satisfy ``p > 2·T`` and
///     ``p > max_degree(f)``.
///
/// Returns
/// -------
/// list[tuple[int, int]]
///     List of ``(coefficient, exponent)`` pairs.
///
/// Raises
/// ------
/// SparseInterpError
///     On invalid prime, prime too small, or inconsistent oracle.
///
/// Example::
///
///     # Recover x^100 + 3·x^17 + 5 from 6 evaluations.
///     p = 997
///     def f(x): return (x**100 + 3*x**17 + 5) % p
///     terms = sparse_interp_univariate(f, 3, p)
///     # terms ≈ [(1, 100), (3, 17), (5, 0)]
#[pyfunction]
#[pyo3(name = "sparse_interp_univariate")]
fn py_sparse_interp_univariate(
    py: Python<'_>,
    eval: Bound<'_, pyo3::types::PyAny>,
    term_bound: usize,
    prime: u64,
) -> PyResult<Vec<(u64, u32)>> {
    // The oracle is arbitrary user code, so it can raise anything — and the
    // core signature is infallible, so an `.expect()` here turned every one of
    // those exceptions into a `PanicException` (a `BaseException`, which a
    // caller's `except Exception` does not catch).  Park the first error and
    // re-raise it after the algorithm returns.
    let oracle_err: std::cell::RefCell<Option<PyErr>> = std::cell::RefCell::new(None);
    let rust_eval = |x: u64| -> u64 {
        if oracle_err.borrow().is_some() {
            return 0;
        }
        match eval.call1((x,)).and_then(|r| r.extract::<u64>()) {
            Ok(v) => v,
            Err(e) => {
                *oracle_err.borrow_mut() = Some(e);
                0
            }
        }
    };
    let terms = core_sparse_interpolate_univariate(&rust_eval, term_bound, prime);
    if let Some(e) = oracle_err.into_inner() {
        return Err(e);
    }
    let terms = terms.map_err(sparse_interp_error_to_py)?;
    let _ = py; // suppress unused warning
    Ok(terms)
}

/// Recover a sparse multivariate polynomial over ``F_p`` from black-box
/// evaluations using Zippel's variable-by-variable algorithm.
///
/// Parameters
/// ----------
/// eval : callable
///     Black-box oracle ``(x₁, …, xₙ) ↦ f(x₁, …, xₙ) mod p``.
///     Called with a Python ``list[int]`` (one int per variable) and
///     must return an ``int``.
/// vars : list[Expr]
///     Symbolic variable expressions in the same order as the
///     coordinates passed to ``eval``.
/// term_bound : int
///     Upper bound ``T`` on the number of nonzero terms.
/// degree_bound : int
///     Upper bound ``D`` on the degree of each individual variable.
///     For the dense fallback, set ``D ≤ T``.
/// prime : int
///     Field characteristic ``p``.  Must satisfy ``p > 2·T`` and
///     ``p > D``.
/// seed : int, optional
///     PRNG seed for random evaluation points (default 0).  Change
///     the seed to recover from occasional Vandermonde singularities.
///
/// Returns
/// -------
/// MultiPolyFp
///     Recovered polynomial with coefficients in ``[0, p)``.
///     On 20-variable inputs this is typically ≥ 5× faster in oracle
///     calls than dense interpolation.
///
/// Raises
/// ------
/// SparseInterpError
///     On invalid prime, prime too small, or inconsistent oracle.
///
/// Example::
///
///     pool = ExprPool()
///     x, y = pool.symbol("x"), pool.symbol("y")
///     p = 1009
///     def f(pt):
///         x_, y_ = pt
///         return (x_ * y_ + 3) % p
///     result = sparse_interp(f, [x, y], term_bound=4, degree_bound=3, prime=p)
#[pyfunction]
#[pyo3(name = "sparse_interp")]
#[pyo3(signature = (eval, vars, term_bound, degree_bound, prime, seed=0))]
fn py_sparse_interp(
    py: Python<'_>,
    eval: Bound<'_, pyo3::types::PyAny>,
    vars: Vec<PyRef<PyExpr>>,
    term_bound: usize,
    degree_bound: u32,
    prime: u64,
    seed: u64,
) -> PyResult<PyMultiPolyFp> {
    same_pool!("sparse_interp"; vars);
    let var_ids: Vec<ExprId> = vars.iter().map(|v| v.id).collect();

    // See `sparse_interp_univariate`: a raising oracle must not become a
    // `PanicException`.
    let oracle_err: std::cell::RefCell<Option<PyErr>> = std::cell::RefCell::new(None);
    let rust_eval = |pt: &[u64]| -> u64 {
        if oracle_err.borrow().is_some() {
            return 0;
        }
        let py_list = crate::pylist(py, pt.iter().copied());
        match eval.call1((py_list,)).and_then(|r| r.extract::<u64>()) {
            Ok(v) => v,
            Err(e) => {
                *oracle_err.borrow_mut() = Some(e);
                0
            }
        }
    };

    let fp = core_sparse_interpolate(&rust_eval, var_ids, term_bound, degree_bound, prime, seed);
    if let Some(e) = oracle_err.into_inner() {
        return Err(e);
    }
    let fp = fp.map_err(sparse_interp_error_to_py)?;
    Ok(PyMultiPolyFp {
        inner: fp,
        pool: None,
    })
}

/// Compute the primitive GCD of two multivariate polynomials over ℤ using
/// sparse interpolation and the Chinese Remainder Theorem (Zippel method).
///
/// Both polynomials must have the same variable list.  The result is the
/// primitive part of ``gcd(f, g)`` with positive leading coefficient.
///
/// Parameters
/// ----------
/// f, g : MultiPoly
///     Input polynomials with the same variable list.
/// term_bound : int
///     Upper bound on the number of nonzero terms in the GCD.
/// degree_bound : int
///     Upper bound on the per-variable degree of the GCD in ``x₂,…,xₙ``.
///     The degree in ``x₁`` is probed automatically.
/// seed : int, optional
///     PRNG seed.  Change on failure (default 0).
///
/// Returns
/// -------
/// MultiPoly
///     The primitive GCD with positive leading coefficient.
///
/// Raises
/// ------
/// SparseGcdError
///     If the interpolation fails or the variable lists are incompatible.
///
/// Examples
/// --------
/// ::
///
///     pool = ExprPool()
///     x, y = pool.symbol("x"), pool.symbol("y")
///     f = MultiPoly.from_symbolic((x - pool.integer(1)) * (x + y), [x, y])
///     g = MultiPoly.from_symbolic((x + pool.integer(1)) * (x + y), [x, y])
///     h = gcd_sparse(f, g, term_bound=4, degree_bound=3)
///     # h represents x + y
#[pyfunction]
#[pyo3(name = "gcd_sparse")]
#[pyo3(signature = (f, g, term_bound, degree_bound, seed=0))]
fn py_gcd_sparse(
    f: PyRef<PyMultiPoly>,
    g: PyRef<PyMultiPoly>,
    term_bound: usize,
    degree_bound: u32,
    seed: u64,
) -> PyResult<PyMultiPoly> {
    same_pool!("gcd_sparse"; f.pool, g.pool);
    let result = core_gcd_sparse_modular(
        f.inner.as_multipoly(),
        g.inner.as_multipoly(),
        term_bound,
        degree_bound,
        seed,
    )
    .map_err(sparse_gcd_error_to_py)?;
    Ok(PyMultiPoly {
        inner: result.into(),
        pool: merge_mp_pool(&f.pool, &g.pool),
    })
}

// ---------------------------------------------------------------------------
// PA-9 — Piecewise Python bindings
// ---------------------------------------------------------------------------

/// Build a piecewise expression from a list of ``(condition, value)`` pairs
/// and a default value.
///
/// Conditions must be ``Predicate`` expressions built with the pool's predicate
/// constructors (``pool.lt``, ``pool.le``, ``pool.gt``, ``pool.ge``, etc.).
/// SymPy's ``(value, condition)`` order is also accepted: a pair whose second
/// element is a predicate and whose first is not is read that way.  A pair in
/// which neither element is a predicate raises ``TypeError`` — it used to be
/// accepted with the value in the condition slot, which ``diff`` and
/// ``eval_expr`` then mis-read.
#[pyfunction(name = "piecewise")]
fn py_piecewise(
    py: Python<'_>,
    branches: Vec<(PyRef<PyExpr>, PyRef<PyExpr>)>,
    default: PyRef<PyExpr>,
) -> PyResult<PyExpr> {
    same_pool!("piecewise"; default, branches);
    let pool_py = default.pool.clone_ref(py);
    let id = {
        let pool = pool_py.borrow(py);
        let is_condition = |e: ExprId| {
            pool.inner.with(e, |d| {
                matches!(
                    d,
                    ExprData::Predicate { .. } | ExprData::Forall { .. } | ExprData::Exists { .. }
                )
            })
        };
        let mut rust_branches: Vec<(ExprId, ExprId)> = Vec::with_capacity(branches.len());
        for (i, (a, b)) in branches.iter().enumerate() {
            let pair = match (is_condition(a.id), is_condition(b.id)) {
                // (condition, value) — the native order; a predicate-valued
                // branch (both elements predicates) keeps this reading too.
                (true, _) => (a.id, b.id),
                // (value, condition) — SymPy's order.
                (false, true) => (b.id, a.id),
                (false, false) => {
                    return Err(PyTypeError::new_err(format!(
                        "piecewise: branch {i} has no condition (neither element is a \
                         predicate). Build conditions with pool.gt / pool.lt / pool.ge / \
                         pool.le / pool.eq / pool.ne — Python's `>` is not overloaded — \
                         e.g. piecewise([(pool.gt(x, pool.integer(0)), x)], default)"
                    )));
                }
            };
            rust_branches.push(pair);
        }
        pool.inner.piecewise(rust_branches, default.id)
    };
    Ok(PyExpr { id, pool: pool_py })
}

// ---------------------------------------------------------------------------
// V3-3 — First-order logic (FOFormula)
// ---------------------------------------------------------------------------

fn require_same_pool(py: Python<'_>, a: &PyExpr, b: &PyExpr) -> PyResult<()> {
    // `PoolError` subclasses `ValueError`, which this used to raise.
    if !a.pool.is(&b.pool) {
        return Err(cross_pool_err(
            "[E-POOL-001] expressions must belong to the same ExprPool".to_string(),
        ));
    }
    let _ = py;
    Ok(())
}

/// Decide satisfiability of a predicate ``Expr``.
///
/// Returns ``False`` if unsatisfiable, ``True`` if satisfiable with no witness
/// variables, a ``dict`` of symbol → value string if a witness is found, or
/// ``None`` if the fragment is unsupported.  ``None`` **never** means
/// "unsatisfiable" — only ``False`` is a proof of that.
///
/// Two fragments are decided, and they are disjoint:
///
/// * **Purely propositional** — every leaf is a bare symbol (read as a Boolean
///   variable, whatever ``Domain`` it was declared with) or ``pool.pred_true()``
///   / ``pool.pred_false()``, combined with ``pred_and`` / ``pred_or`` /
///   ``pred_not`` (equivalently :func:`And` / :func:`Or` / :func:`Not`).  This
///   fragment is decided **completely** by DPLL: it returns ``None`` only if
///   the search exceeds its budget of 2 000 000 branching decisions, never
///   because it gave up thinking.  Wide formulas (more than 64 symbols) and
///   formulas with shared sub-formulas (``Xor`` parity chains, carry chains)
///   are encoded on their DAG, so their size is what they share, not what
///   they unfold to.
///   ``→`` and ``↔`` are in it once written out: ``a → b`` is
///   ``Or(Not(a), b)`` and ``a ↔ b`` is ``And(Or(Not(a), b), Or(Not(b), a))``;
///   the kernel has no separate implication node (:func:`Implies`,
///   :func:`Equivalent`, :func:`Xor` and :func:`ITE` build these forms).
/// * **One real symbol against rational constants** — ``x < 3``, ``x >= 1/2``
///   and Boolean combinations of them, decided by interval intersection.  This
///   one is *incomplete*: ``None`` is common, and expected.
///
/// Everything else is ``None``, including — deliberately — any formula that
/// **mixes** a Boolean symbol with an arithmetic relation (``A ∧ x > 0``), any
/// formula over two or more real symbols, and anything quantified.  Deciding
/// those needs a Boolean-plus-theory combination this function does not
/// implement; the cheap alternative, abstracting each relation to a fresh
/// proposition, is sound for "unsatisfiable" only and would call
/// ``x > 0 ∧ x < 0`` satisfiable.  Send them to :func:`decide` (real
/// quantifier elimination by CAD) or to :mod:`alkahest.smt` instead.
///
/// A witness ``dict`` is **homogeneous**, so a caller can tell which path
/// answered from any one value: propositional witnesses map every symbol to
/// ``"true"`` or ``"false"``, interval witnesses map every symbol to a rational
/// literal such as ``"1/2"``.  The two never appear in the same dict.
///
/// >>> import alkahest as ak
/// >>> p = ak.ExprPool()
/// >>> A, B = p.symbol("A"), p.symbol("B")
/// >>> ak.satisfiable(p.pred_and([p.pred_or([A, B]), p.pred_not(A), p.pred_not(B)]))
/// False
/// >>> sorted(ak.satisfiable(p.pred_and([p.pred_or([A, B]), p.pred_not(A)])).items())
/// [('A', 'false'), ('B', 'true')]
#[pyfunction(name = "satisfiable")]
fn py_satisfiable(py: Python<'_>, formula: PyRef<PyExpr>) -> PyResult<Py<PyAny>> {
    let pool = formula.pool.borrow(py);
    guard_depth(&pool.inner, formula.id)?;
    let out: Py<PyAny> = match core_satisfiable(formula.id, &pool.inner) {
        CoreSatisfiability::Unsat => false.into_py_any(py)?,
        CoreSatisfiability::Unknown => py.None(),
        CoreSatisfiability::Sat(m) => {
            if m.is_empty() {
                true.into_py_any(py)?
            } else {
                let d = PyDict::new(py);
                for (k, v) in m {
                    d.set_item(k, v)?;
                }
                d.into_py_any(py)?
            }
        }
    };
    Ok(out)
}

/// ``∀ var . body`` (same pool).
#[pyfunction(name = "Forall")]
fn py_forall(py: Python<'_>, var: PyRef<PyExpr>, body: PyRef<PyExpr>) -> PyResult<PyExpr> {
    require_same_pool(py, &var, &body)?;
    let pool_py = var.pool.clone_ref(py);
    let id = pool_py.borrow(py).inner.forall(var.id, body.id);
    Ok(PyExpr { id, pool: pool_py })
}

/// ``∃ var . body`` (same pool).
#[pyfunction(name = "Exists")]
fn py_exists(py: Python<'_>, var: PyRef<PyExpr>, body: PyRef<PyExpr>) -> PyResult<PyExpr> {
    require_same_pool(py, &var, &body)?;
    let pool_py = var.pool.clone_ref(py);
    let id = pool_py.borrow(py).inner.exists(var.id, body.id);
    Ok(PyExpr { id, pool: pool_py })
}

fn cad_witness_symbol_name(pool: &ExprPool, sym: ExprId) -> PyResult<String> {
    match pool.get(sym) {
        alkahest_core::ExprData::Symbol { name, .. } => Ok(name.clone()),
        _ => Err(PyTypeError::new_err(
            "CAD witness uses non-symbol ExprId (internal error)",
        )),
    }
}

/// Decide a closed polynomial sentence over ℝ (one outer `\forall`/`\exists`; purely
/// polynomial body in the bound symbol with integer coefficients).
///
/// Returns ``(truth, witness_or_none)`` where ``witness`` maps symbol names to
/// rational decimal strings when an existential sentence is deduced satisfied.
#[pyfunction(name = "decide")]
fn py_decide(py: Python<'_>, formula: PyRef<PyExpr>) -> PyResult<(bool, Py<PyAny>)> {
    let pool_py = formula.pool.clone_ref(py);
    let bor = pool_py.borrow(py);
    let inner = &bor.inner;
    guard_depth(inner, formula.id)?;
    let r = core_decide_expr(formula.id, inner).map_err(cad_error_to_py)?;
    let wit: Py<PyAny> = match r.witness {
        None => py.None(),
        Some(m) => {
            let d = PyDict::new(py);
            for (sym, rat) in m {
                let name = cad_witness_symbol_name(inner, sym)?;
                d.set_item(name, rat.to_string())?;
            }
            d.into_py_any(py)?
        }
    };
    Ok((r.truth, wit))
}

// ---------------------------------------------------------------------------
// P1 item 9 — rigorous global bounds (Taylor models / validated numerics)
// ---------------------------------------------------------------------------

fn validated_error_to_py(e: CoreValidatedError) -> PyErr {
    Python::attach(|py| {
        let exc_type = py.get_type::<PyValidatedError>();
        make_structured_err(py, &exc_type, &e)
    })
}

// ---------------------------------------------------------------------------
// P1 item 8 — positivity certificates (SOS / Positivstellensatz)
// ---------------------------------------------------------------------------

fn sos_error_to_py(e: CoreSosError, mut side: SideChannel) -> PyErr {
    Python::attach(|py| {
        // Before `SosError`: `E-SOS-002` already conflates "exhausted" with
        // "not attempted", and a loop that reads a budget stop as "not SOS"
        // records a false negative. See `budget_trip_to_py`.
        if let Some(err) = side.budget_err(py) {
            return err;
        }
        let exc_type = py.get_type::<PySosError>();
        make_structured_err(py, &exc_type, &e)
    })
}

fn verdict_str(v: CoreVerdict) -> &'static str {
    match v {
        CoreVerdict::True => "true",
        CoreVerdict::False => "false",
        CoreVerdict::Undecided => "undecided",
    }
}

/// A **rigorous** enclosure: the true value is guaranteed to lie in
/// ``[lower, upper]``.
///
/// Returned by :func:`alkahest.bound_on_box` and
/// :func:`alkahest.verified_integral`. The bound may be *wide*, but it is
/// never *wrong* — that is the whole contract. Check
/// :attr:`budget_exhausted` to see whether it is as tight as you asked for.
#[pyclass(name = "Enclosure")]
struct PyEnclosure {
    #[pyo3(get)]
    lower: f64,
    #[pyo3(get)]
    upper: f64,
    #[pyo3(get)]
    budget_exhausted: bool,
    #[pyo3(get)]
    subdivisions: usize,
}

#[pymethods]
impl PyEnclosure {
    /// Width of the enclosure.
    #[getter]
    fn width(&self) -> f64 {
        self.upper - self.lower
    }

    /// True if `v` is inside the rigorous enclosure.
    fn contains(&self, v: f64) -> bool {
        self.lower <= v && v <= self.upper
    }

    fn __repr__(&self) -> String {
        format!(
            "Enclosure([{}, {}], budget_exhausted={}, subdivisions={})",
            self.lower, self.upper, self.budget_exhausted, self.subdivisions
        )
    }
}

/// An exact, re-checkable proof that a polynomial is non-negative.
///
/// Returned by :func:`alkahest.sos_decompose` and :func:`alkahest.prove_nonneg`.
/// The identity it carries has already been re-expanded and compared against
/// the target exactly; :meth:`verify` re-runs that check on demand, so a
/// downstream consumer never has to trust the search that produced it.
#[pyclass(name = "PositivityCertificate")]
struct PyPositivityCertificate {
    inner: CorePositivityCertificate,
    pool: Py<PyExprPool>,
}

#[pymethods]
impl PyPositivityCertificate {
    /// ``"sos"``, ``"handelman"`` or ``"putinar"``.
    #[getter]
    fn kind(&self) -> String {
        self.inner.kind.as_str().to_string()
    }

    /// The basis degree (unconstrained) or Handelman level actually used.
    #[getter]
    fn degree(&self) -> u32 {
        self.inner.degree
    }

    /// Number of squares in the decomposition.
    #[getter]
    fn num_squares(&self) -> usize {
        self.inner.num_squares()
    }

    /// The certificate identity, e.g. ``p = 1*(x - y)^2 + 2*(y)^2``.
    #[getter]
    fn identity(&self) -> String {
        self.inner.identity_string()
    }

    /// The claim being certified, e.g. ``p >= 0 on {g_0 >= 0, g_1 >= 0}``.
    #[getter]
    fn claim(&self) -> String {
        self.inner.claim_string()
    }

    /// How the search proceeded — the audit trail.
    #[getter]
    fn log(&self) -> Vec<String> {
        self.inner.log.clone()
    }

    /// The right-hand side of the identity as an :class:`Expr`.
    #[getter]
    fn expression(&self, py: Python<'_>) -> PyExpr {
        let id = {
            let pool = self.pool.borrow(py);
            self.inner.to_expr(&pool.inner)
        };
        PyExpr {
            id,
            pool: self.pool.clone_ref(py),
        }
    }

    /// The certificate's summands, as ``[(weight, [(c, q), ...]), ...]``.
    ///
    /// Each entry is one multiplier term ``weight · Σ c·q²``: ``weight`` is the
    /// product of the constraints it multiplies (the integer ``1`` for the
    /// unconstrained ``σ₀``), and every ``(c, q)`` is a positive rational
    /// ``c`` and a rational polynomial ``q``. Summing ``weight·c·q**2`` over
    /// everything re-expands exactly to the target (or to ``target·σ`` for a
    /// Reznick multiplier certificate).
    #[getter]
    fn multipliers(&self, py: Python<'_>) -> Vec<(PyExpr, Vec<(PyExpr, PyExpr)>)> {
        let pool_ref = self.pool.borrow(py);
        let pool = &pool_ref.inner;
        let vars = &self.inner.vars;
        let mk = |id: ExprId| PyExpr {
            id,
            pool: self.pool.clone_ref(py),
        };
        let mut out = Vec::new();
        for m in &self.inner.terms {
            let weight = match m.constraints.len() {
                0 => pool.integer(1),
                1 => self.inner.constraints[m.constraints[0]].to_expr(vars, pool),
                _ => pool.mul(
                    m.constraints
                        .iter()
                        .map(|&i| self.inner.constraints[i].to_expr(vars, pool))
                        .collect(),
                ),
            };
            let squares = m
                .sos
                .terms
                .iter()
                .map(|t| {
                    let c = if *t.coeff.denom() == 1 {
                        pool.integer(t.coeff.numer().clone())
                    } else {
                        pool.rational(t.coeff.numer().clone(), t.coeff.denom().clone())
                    };
                    (mk(c), mk(t.square.to_expr(vars, pool)))
                })
                .collect();
            out.push((mk(weight), squares));
        }
        out
    }

    /// Re-run the exact verification. Always ``True`` for a certificate that
    /// was returned (the search refuses rather than returning an unverified
    /// one); exposed so a caller can check independently.
    fn verify(&self) -> PyResult<bool> {
        match self.inner.verify() {
            Ok(()) => Ok(true),
            Err(why) => Err(sos_error_to_py(
                CoreSosError::VerificationFailed(why),
                SideChannel::default(),
            )),
        }
    }

    /// Lean 4 rendering of the identity, or ``None`` when it cannot be emitted
    /// soundly.
    fn to_lean(&self) -> Option<String> {
        self.inner.to_lean()
    }

    fn __repr__(&self) -> String {
        format!(
            "PositivityCertificate(kind={}, degree={}, squares={})",
            self.inner.kind.as_str(),
            self.inner.degree,
            self.inner.num_squares()
        )
    }
}

fn parse_box(
    py: Python<'_>,
    boxes: Vec<(PyRef<PyExpr>, f64, f64)>,
) -> (Py<PyExprPool>, Vec<(ExprId, f64, f64)>) {
    let pool = boxes[0].0.pool.clone_ref(py);
    let out = boxes.iter().map(|(v, lo, hi)| (v.id, *lo, *hi)).collect();
    (pool, out)
}

/// Whether the validated-bounds subsystem can bound an expression at all.
///
/// Returned by :func:`alkahest.bounds_supported`. Truthy exactly when every
/// construct in the expression has a rigorous Taylor-model rule, so it drops
/// into ``if ak.bounds_supported(f):``.
///
/// Attributes
/// ----------
/// supported : bool
///     The verdict. ``bool(self)`` is the same value.
/// blocker : str or None
///     The evaluator's own description of the **first** construct it has no
///     rule for (``"function `bessel_j0`"``), or ``None`` when supported.
/// functions : list of str
///     Every function in the expression with no Taylor-model rule, sorted.
///     Empty when ``supported`` is ``True`` — and possibly empty when it is
///     ``False``, if the blocker is a node kind rather than a function.
/// detail : str
///     One-sentence human explanation.
#[pyclass(name = "BoundsSupport", frozen)]
struct PyBoundsSupport {
    #[pyo3(get)]
    supported: bool,
    #[pyo3(get)]
    blocker: Option<String>,
    #[pyo3(get)]
    functions: Vec<String>,
    #[pyo3(get)]
    detail: String,
}

#[pymethods]
impl PyBoundsSupport {
    fn __bool__(&self) -> bool {
        self.supported
    }

    /// The verdict as a plain dict, for logging and JSON.
    fn as_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let d = PyDict::new(py);
        d.set_item("supported", self.supported)?;
        d.set_item("blocker", self.blocker.clone())?;
        d.set_item("functions", self.functions.clone())?;
        d.set_item("detail", &self.detail)?;
        d.into_py_any(py)
    }

    fn __repr__(&self) -> String {
        match &self.blocker {
            None => "BoundsSupport(supported=True)".to_string(),
            Some(what) => format!("BoundsSupport(supported=False, blocker={what:?})"),
        }
    }
}

/// `alkahest.bounds_supported(expr) -> BoundsSupport`
///
/// Can the validated-bounds subsystem bound this expression at all?
///
/// :func:`bound_on_box`, :func:`verified_integral`, :func:`verified_no_roots`
/// and :func:`verified_sign` all evaluate through the same Taylor-model
/// evaluator, and it refuses any construct it has no rigorous rule for with
/// ``E-VALIDATED-001``. This answers that question *without running the
/// bound*, so a planning loop can pick a certifiable route instead of
/// discovering the boundary by hitting it.
///
/// The answer is produced by running the real evaluator on a probe box, so it
/// cannot drift from what :func:`bound_on_box` does. The same information per
/// primitive is the ``taylor_model`` flag in
/// ``capabilities()["primitives"]``.
///
/// **What it does not promise.** ``True`` means no ``E-VALIDATED-001``. A
/// supported function can still be refused on a *particular box* for a
/// domain violation (``E-VALIDATED-003``, e.g. ``log`` on ``[-2, -1]``) or a
/// non-finite enclosure (``E-VALIDATED-004``) — those depend on the box, not
/// on the expression, so no box-free predicate can rule them out.
///
/// Note this is a different question from :func:`alkahest.certifiable`, which
/// asks whether an operation emits a **Lean** certificate. A rigorous
/// enclosure is not a Lean proof term, and the validated subsystem is not in
/// the certificate ledger; conflating the two under one predicate would make
/// a ``True`` mean two different kinds of evidence.
///
/// Examples
/// --------
/// >>> import alkahest as ak
/// >>> p = ak.ExprPool(); x = p.symbol("x")
/// >>> bool(ak.bounds_supported(ak.sin(x) * ak.exp(x)))
/// True
/// >>> bool(ak.bounds_supported(ak.bessel_j0(x)))   # covered since 3.9.0
/// True
/// >>> answer = ak.bounds_supported(ak.floor(x))
/// >>> bool(answer), answer.functions
/// (False, ['floor'])
#[pyfunction]
#[pyo3(name = "bounds_supported")]
fn py_bounds_supported(py: Python<'_>, expr: PyRef<PyExpr>) -> PyResult<PyBoundsSupport> {
    guard_expr_depth(py, &expr)?;
    let pool_py = expr.pool.clone_ref(py);
    let pool = pool_py.borrow(py);
    let blocker = alkahest_core::taylor_model_refusal(expr.id, &pool.inner);
    let functions = alkahest_core::taylor_model_blockers(expr.id, &pool.inner);
    let detail = match &blocker {
        None => "every construct has a rigorous Taylor-model rule; the validated-bounds \
                 entry points will not refuse this expression with E-VALIDATED-001 (a \
                 particular box may still hit a domain violation)"
            .to_string(),
        Some(what) => format!(
            "the validated-bounds subsystem has no rigorous Taylor-model rule for \
             {what}; bound_on_box would refuse with E-VALIDATED-001"
        ),
    };
    Ok(PyBoundsSupport {
        supported: blocker.is_none(),
        blocker,
        functions,
        detail,
    })
}

// ---------------------------------------------------------------------------
// Interruptible native calls (validated-bounds entry points)
// ---------------------------------------------------------------------------

/// How often the calling thread comes back for the GIL to look for signals.
const INTERRUPT_POLL: std::time::Duration = std::time::Duration::from_millis(25);

/// Run a long native call so that `KeyboardInterrupt`, `signal.setitimer` and
/// friends actually fire while it is running.
///
/// `py.detach` alone is not enough, and it is worth being precise about
/// why. CPython runs a Python-level signal handler only in the **main thread**,
/// and only when that thread is executing bytecode. A handler installed by
/// `signal.signal` therefore cannot run while the main thread is inside a Rust
/// call — with or without the GIL held — so a `setitimer(60)` around a
/// three-minute `verified_sign` fired at three minutes, which is not a timeout.
///
/// So the work is moved to a scoped worker thread and the calling thread stays
/// in a poll loop, reacquiring the GIL every [`INTERRUPT_POLL`] just long
/// enough to call `PyErr_CheckSignals`. When that raises, the process-wide
/// cooperative cancellation flag is set; the searches in
/// `alkahest_core::validated::bounds` check it at every subdivision and wind
/// down the way an exhausted `max_subdivisions` does, so the worker returns
/// promptly with a wider-but-sound answer, which is then discarded in favour of
/// the Python exception.
///
/// Two consequences worth stating rather than leaving to be discovered:
///
/// * `std::thread::scope` joins the worker before returning, so the borrow of
///   the `ExprPool` cannot outlive the call and no work is left running behind
///   the caller's back.
/// * The work runs on another thread, and the budget stack pushed by
///   `ak.context(budget=...)` is thread-local, so the worker **enters the
///   caller's budget frame and ambient assumptions**
///   (`alkahest_core::thread_context::ThreadContext`) before it starts. This
///   used to be missing: a `verified_sign` on a 2-D Black–Scholes box ran for
///   115 s under `Budget(wall_ms=...)` because the worker never saw it.
///   Cancellation is a process-wide atomic and crosses on its own.
///
/// A budget stop inside the worker makes the searches return a wider-but-sound
/// answer; [`run_interruptible`] turns that into `BudgetExceededError`, while
/// [`run_interruptible_budgeted`] hands the trip back so a caller whose answer
/// is still certified (a `"true"`/`"false"` verdict) can keep it.
fn run_interruptible<T, F>(py: Python<'_>, f: F) -> PyResult<T>
where
    F: FnOnce() -> T + Send,
    T: Send,
{
    let (value, trip) = run_interruptible_budgeted(py, f)?;
    match trip {
        Some(t) => Err(budget_trip_into_py(t)),
        None => Ok(value),
    }
}

/// [`run_interruptible`], returning the budget trip (if any) recorded on the
/// worker instead of raising it.
fn run_interruptible_budgeted<T, F>(
    py: Python<'_>,
    f: F,
) -> PyResult<(T, Option<alkahest_core::budget::BudgetTrip>)>
where
    F: FnOnce() -> T + Send,
    T: Send,
{
    // Preserve a cancellation the caller had already requested: clearing one we
    // did not set would silently resurrect somebody else's abandoned search.
    let preset = alkahest_core::budget::is_cancelled();
    // The caller's budget frame and ambient assumptions, for the worker; the
    // steps it spends are charged back when `ctx` is dropped, here.
    let ctx = alkahest_core::thread_context::ThreadContext::capture();
    let ctx = &ctx;
    let mut interrupt: Option<PyErr> = None;
    let value = py.detach(|| {
        std::thread::scope(|scope| {
            let handle = scope.spawn(move || {
                let _ctx = ctx.enter();
                alkahest_core::budget::clear_trip();
                let v = f();
                (v, alkahest_core::budget::take_trip())
            });
            while !handle.is_finished() {
                std::thread::sleep(INTERRUPT_POLL);
                if interrupt.is_some() {
                    continue;
                }
                if let Err(e) = Python::attach(|py| py.check_signals()) {
                    interrupt = Some(e);
                    alkahest_core::budget::request_cancel();
                }
            }
            handle.join()
        })
    });
    if interrupt.is_some() && !preset {
        alkahest_core::budget::clear_cancel();
    }
    let value = value.map_err(|_| {
        pyo3::exceptions::PyRuntimeError::new_err("the validated-bounds worker thread panicked")
    })?;
    match interrupt {
        Some(e) => Err(e),
        None => Ok(value),
    }
}

/// `alkahest.bound_on_box(expr, box, *, order=6, prec=128, tol=1e-9, max_subdivisions=2048)`
///
/// Rigorous enclosure of the **range** of `expr` over an axis-aligned box,
/// via Taylor models plus Moore–Skelboe branch-and-bound.
///
/// `box` is a list of `(variable, lo, hi)`. The returned
/// :class:`Enclosure` is a guaranteed outer bound; when the work budget runs
/// out it is returned anyway with ``budget_exhausted=True`` — wide but true.
#[pyfunction]
#[pyo3(name = "bound_on_box", signature = (expr, r#box, *, order = 6, prec = 128, tol = 1e-9, max_subdivisions = 2048))]
fn py_bound_on_box(
    py: Python<'_>,
    expr: PyRef<PyExpr>,
    r#box: Vec<(PyRef<PyExpr>, f64, f64)>,
    order: usize,
    prec: u32,
    tol: f64,
    max_subdivisions: usize,
) -> PyResult<PyEnclosure> {
    same_pool!("bound_on_box"; expr, r#box);
    if r#box.is_empty() {
        return Err(PyValueError::new_err(
            "bound_on_box: the box must constrain at least one variable",
        ));
    }
    let prec = checked_prec(prec)?;
    guard_expr_depth(py, &expr)?;
    let (pool_py, boxes) = parse_box(py, r#box);
    let opts = CoreBoundOptions {
        order,
        prec,
        tol,
        max_subdivisions,
    };
    let pool = pool_py.borrow(py);
    let (id, inner) = (expr.id, &pool.inner);
    let r = run_interruptible(py, || core_bound_on_box(id, inner, &boxes, &opts))?
        .map_err(validated_error_to_py)?;
    Ok(PyEnclosure {
        lower: r.lower(),
        upper: r.upper(),
        budget_exhausted: r.budget_exhausted,
        subdivisions: r.subdivisions,
    })
}

/// `alkahest.verified_integral(expr, var, a, b, *, order=8, prec=128, tol=1e-9, max_subdivisions=4096)`
///
/// Rigorous enclosure of ``∫_a^b expr d(var)`` by Taylor-model quadrature.
///
/// Unlike :func:`integrate_definite`, this never needs a closed form — and
/// unlike a floating-point quadrature, the answer is a *theorem*: the true
/// integral is guaranteed to lie in the returned interval. Refuses on
/// singular or improper integrands rather than guessing.
///
/// A **removable** singularity is not a refusal: an integrand written as
/// ``N(x)/D(x)`` whose two halves vanish at the same point ``p``, to the same
/// order, with some ``D**(d)(p) != 0`` — ``log(1+x)/x`` on ``[0, 1]``,
/// ``sin(x)/x`` on ``[-1, 1]``, ``(1-cos(x))/(x*x)`` on ``[0, 1]`` — is
/// enclosed via Cauchy's mean value theorem, iterated as many times as the
/// order of the zero requires, and the value returned is the integral of the
/// continuous extension. The zeros are checked *symbolically*, so a genuine
/// pole is never mistaken for a removable one.
///
/// A **bounded** integrand whose Taylor model runs out of *domain* rather than
/// out of function is not a refusal either. ``asin`` and ``acos`` on
/// ``[0, 1]``, ``sqrt(1 - x*x)`` on ``[0, 1]``, ``sqrt(x)`` and ``x**x`` on
/// ``[0, 1]`` are all finite and continuous on the closed interval, but the
/// Taylor rule needs a derivative bound it does not have at the end of the
/// domain, so no model exists on the last panel however far it is bisected.
/// That panel is closed with a ``width * range`` bound computed by interval
/// arithmetic, which needs no derivative. The panel is of order ``2**-60`` of
/// the interval by then, so the crude bound costs essentially nothing.
///
/// An **unbounded** integrand is still refused, whether or not the integral
/// converges (``-log(x)`` on ``[0, 1]``, ``1/sqrt(1-x*x)`` on ``[0, 1]``): the
/// integral exists, but no rigorous enclosure of the *integrand* does, and no
/// bounded range exists either. The :exc:`ValidatedError` message names the
/// Taylor rule that stopped and where, and does not claim the integral fails
/// to exist.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(name = "verified_integral", signature = (expr, var, a, b, *, order = 8, prec = 128, tol = 1e-9, max_subdivisions = 4096))]
fn py_verified_integral(
    py: Python<'_>,
    expr: PyRef<PyExpr>,
    var: PyRef<PyExpr>,
    a: f64,
    b: f64,
    order: usize,
    prec: u32,
    tol: f64,
    max_subdivisions: usize,
) -> PyResult<PyEnclosure> {
    same_pool!("verified_integral"; expr, var);
    let prec = checked_prec(prec)?;
    guard_expr_depth(py, &expr)?;
    let pool_py = expr.pool.clone_ref(py);
    let opts = CoreIntegralOptions {
        order,
        prec,
        tol,
        max_subdivisions,
    };
    let pool = pool_py.borrow(py);
    let (id, var_id, inner) = (expr.id, var.id, &pool.inner);
    let r = run_interruptible(py, || {
        core_verified_integral(id, inner, var_id, a, b, &opts)
    })?
    .map_err(validated_error_to_py)?;
    Ok(PyEnclosure {
        lower: r.lower(),
        upper: r.upper(),
        budget_exhausted: r.budget_exhausted,
        subdivisions: r.subdivisions,
    })
}

/// `alkahest.verified_no_roots(expr, box, ...) -> "true" | "false" | "undecided"`
///
/// Three-valued: ``"true"`` proves `expr` has no root anywhere in the box,
/// ``"false"`` proves it does, and ``"undecided"`` means neither could be
/// established within the budget. The third is never collapsed into the
/// other two.
///
/// ``"false"`` is certified by the intermediate value theorem: the box is
/// first proven free of poles and branch cuts (so `expr` is continuous on it),
/// then the box is subdivided until two points are found at which `expr` is
/// rigorously proven to have opposite signs. A box is convex, so the segment
/// joining them stays inside it and `expr` must vanish somewhere along it.
/// Because the two points need not be the box's own endpoints, an even number
/// of roots no longer defeats the test — ``x*x - 2`` on ``[-2, 2]`` is
/// ``"false"``.
///
/// A root that never produces a sign change — a double root such as
/// ``(x-1)**2`` — stays ``"undecided"``: no witness exists, and none is
/// invented.
#[pyfunction]
#[pyo3(name = "verified_no_roots", signature = (expr, r#box, *, order = 6, prec = 128, tol = 1e-9, max_subdivisions = 2048))]
fn py_verified_no_roots(
    py: Python<'_>,
    expr: PyRef<PyExpr>,
    r#box: Vec<(PyRef<PyExpr>, f64, f64)>,
    order: usize,
    prec: u32,
    tol: f64,
    max_subdivisions: usize,
) -> PyResult<String> {
    same_pool!("verified_no_roots"; expr, r#box);
    if r#box.is_empty() {
        return Err(PyValueError::new_err(
            "verified_no_roots: the box must constrain at least one variable",
        ));
    }
    let prec = checked_prec(prec)?;
    guard_expr_depth(py, &expr)?;
    let (pool_py, boxes) = parse_box(py, r#box);
    let opts = CoreBoundOptions {
        order,
        prec,
        tol,
        max_subdivisions,
    };
    let pool = pool_py.borrow(py);
    let (id, inner) = (expr.id, &pool.inner);
    let (v, trip) =
        run_interruptible_budgeted(py, || core_verified_no_roots(id, inner, &boxes, &opts))?;
    let v = v.map_err(validated_error_to_py)?;
    undecided_or_trip(v, trip)
}

/// A verdict from a validated search that may have been stopped by a budget.
///
/// `"true"` and `"false"` are certified whatever stopped the search — a stop
/// only ever widens the enclosures they were read from — so they are kept. An
/// `"undecided"` reached after a budget trip says nothing about the input, so
/// it becomes `BudgetExceededError` (`E-BUDGET-*`) rather than a verdict.
fn undecided_or_trip(
    v: CoreVerdict,
    trip: Option<alkahest_core::budget::BudgetTrip>,
) -> PyResult<String> {
    match (v, trip) {
        (CoreVerdict::Undecided, Some(t)) => Err(budget_trip_into_py(t)),
        (v, _) => Ok(verdict_str(v).to_string()),
    }
}

/// `alkahest.verified_sign(expr, box, predicate, ...) -> "true" | "false" | "undecided"`
///
/// `predicate` is one of ``"positive"``, ``"negative"``, ``"nonnegative"``,
/// ``"nonpositive"``. A ``"false"`` verdict is itself certified — either the
/// enclosure proves the predicate fails everywhere, or a rigorously evaluated
/// point witnesses the failure.
///
/// An inequality that is **tight at an endpoint** of the box is still decided.
/// Subdivision alone cannot do it — where the margin vanishes, every enclosure
/// of the range straddles zero — so the box is split: a collar at the endpoint
/// is handled by a truncated Taylor expansion with a proven Lagrange remainder,
/// the rest by branch-and-bound. That covers the classical sharp trigonometric
/// inequalities (Cusa–Huygens, Mitrinović–Adamović, Wilker, Huygens, Jordan) on
/// boxes reaching ``x = 0``. Tightness in the *interior* is not covered and
/// stays ``"undecided"``.
///
/// ``"undecided"`` is **not monotone in the box**: it is a search verdict, not
/// a logical one, and a box that stops just short of the point an inequality is
/// tight at gets a much weaker collar than one that reaches it. A box that
/// stops short of ``x = 0`` is retried with the collar planted at ``0`` — a
/// ``"true"`` on the larger box implies ``"true"`` on the box asked about — so
/// the classical inequalities decide on ``[1e-12, pi/2]`` as well as on
/// ``[0, pi/2]``. For a statement tight somewhere else the effect remains: on
/// ``"undecided"``, try the *larger* box whose endpoint is the tight point
/// before concluding the statement is out of reach.
///
/// ``tol`` sets the tolerance of the *enclosure*, not of the verdict: it is an
/// absolute width, so it does not bound how close to zero the answer may be.
/// Once the enclosure has been computed, the search is re-run with the sign
/// itself as the stopping rule, which is what decides an inequality whose
/// margin is narrower than ``tol``.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(name = "verified_sign", signature = (expr, r#box, predicate, *, order = 6, prec = 128, tol = 1e-9, max_subdivisions = 2048))]
fn py_verified_sign(
    py: Python<'_>,
    expr: PyRef<PyExpr>,
    r#box: Vec<(PyRef<PyExpr>, f64, f64)>,
    predicate: &str,
    order: usize,
    prec: u32,
    tol: f64,
    max_subdivisions: usize,
) -> PyResult<String> {
    same_pool!("verified_sign"; expr, r#box);
    if r#box.is_empty() {
        return Err(PyValueError::new_err(
            "verified_sign: the box must constrain at least one variable",
        ));
    }
    let prec = checked_prec(prec)?;
    guard_expr_depth(py, &expr)?;
    let pred = match predicate {
        "positive" => CoreSignPredicate::Positive,
        "negative" => CoreSignPredicate::Negative,
        "nonnegative" => CoreSignPredicate::NonNegative,
        "nonpositive" => CoreSignPredicate::NonPositive,
        other => {
            return Err(PyValueError::new_err(format!(
                "verified_sign: predicate must be one of 'positive', 'negative', \
                 'nonnegative', 'nonpositive', got {other:?}"
            )))
        }
    };
    let (pool_py, boxes) = parse_box(py, r#box);
    let opts = CoreBoundOptions {
        order,
        prec,
        tol,
        max_subdivisions,
    };
    let pool = pool_py.borrow(py);
    let (id, inner) = (expr.id, &pool.inner);
    let (v, trip) =
        run_interruptible_budgeted(py, || core_verified_sign(id, inner, &boxes, pred, &opts))?;
    let v = v.map_err(validated_error_to_py)?;
    undecided_or_trip(v, trip)
}

/// `alkahest.sos_decompose(expr, vars, *, basis_degree=None) -> PositivityCertificate`
///
/// Exact rational sum-of-squares decomposition ``p = Σ_j σ_j·q_j²``.
///
/// Raises :exc:`alkahest.SosError` rather than guessing: ``E-SOS-003`` with a
/// witness point when ``p`` is negative somewhere, ``E-SOS-002`` when no
/// certificate of the searched shape exists at this basis degree (which is
/// *not* a proof that none exists — see the docs).
#[pyfunction]
#[pyo3(name = "sos_decompose", signature = (expr, vars, *, basis_degree = None))]
fn py_sos_decompose(
    py: Python<'_>,
    expr: PyRef<PyExpr>,
    vars: Vec<PyRef<PyExpr>>,
    basis_degree: Option<u32>,
) -> PyResult<PyPositivityCertificate> {
    same_pool!("sos_decompose"; expr, vars);
    let pool_py = expr.pool.clone_ref(py);
    let var_ids: Vec<ExprId> = vars.iter().map(|v| v.id).collect();
    let opts = CoreSosOpts {
        basis_degree,
        ..Default::default()
    };
    let inner = {
        let pool = pool_py.borrow(py);
        guard_depth(&pool.inner, expr.id)?;
        let (r, side) = core_call(|| core_sos_decompose(expr.id, &var_ids, &pool.inner, &opts));
        r.map_err(|e| sos_error_to_py(e, side))?
    };
    Ok(PyPositivityCertificate {
        inner,
        pool: pool_py,
    })
}

/// `alkahest.prove_nonneg(expr, vars, *, constraints=(), basis_degree=None, level=2)`
///
/// Prove ``p ≥ 0`` on ``{x : g_i(x) ≥ 0}`` with a Handelman-style certificate
/// ``p = Σ_α c_α·Π g_i^{α_i}`` (``c_α ≥ 0``). With no constraints this is
/// :func:`sos_decompose`.
#[pyfunction]
#[pyo3(name = "prove_nonneg", signature = (expr, vars, *, constraints = None, basis_degree = None, level = 2))]
fn py_prove_nonneg(
    py: Python<'_>,
    expr: PyRef<PyExpr>,
    vars: Vec<PyRef<PyExpr>>,
    constraints: Option<Vec<PyRef<PyExpr>>>,
    basis_degree: Option<u32>,
    level: u32,
) -> PyResult<PyPositivityCertificate> {
    same_pool!("prove_nonneg"; expr, vars, constraints);
    let pool_py = expr.pool.clone_ref(py);
    guard_expr_depth(py, &expr)?;
    let var_ids: Vec<ExprId> = vars.iter().map(|v| v.id).collect();
    let cons: Vec<ExprId> = constraints
        .map(|cs| cs.iter().map(|c| c.id).collect())
        .unwrap_or_default();
    let opts = CoreSosOpts {
        basis_degree,
        level,
    };
    let inner = {
        let pool = pool_py.borrow(py);
        let (r, side) =
            core_call(|| core_prove_nonneg(expr.id, &cons, &var_ids, &pool.inner, &opts));
        r.map_err(|e| sos_error_to_py(e, side))?
    };
    Ok(PyPositivityCertificate {
        inner,
        pool: pool_py,
    })
}

/// `alkahest.prove_nonneg_on(expr, vars, constraints=(), *, equalities=(), level=None)`
///
/// Prove ``expr ≥ 0`` on the semialgebraic set ``{g_i ≥ 0, h_j = 0}`` with a
/// **Putinar** (quadratic-module) certificate
/// ``expr = σ₀ + Σ σ_i·g_i + Σ λ_j·h_j``, every ``σ`` an explicit sum of
/// squares of rational polynomials and every ``λ`` a rational polynomial.
///
/// ``constraints`` items are a polynomial ``g`` (meaning ``g ≥ 0``) or a
/// comparison built with ``pool.ge``/``pool.le``/``pool.gt``/``pool.lt``
/// (strict ones are relaxed to their closure, which is sound) or
/// ``pool.pred_eq`` (an equality). ``equalities`` items are ``h`` (meaning
/// ``h = 0``) or ``pool.pred_eq(a, b)``. ``level`` is the relaxation order
/// ``k``: every summand has degree ``≤ 2k``; ``None`` tries the smallest
/// level that can work and two more.
///
/// Returns a :class:`PositivityCertificate` with ``kind == "putinar"``,
/// already re-verified exactly; equalities appear in it as the pair
/// ``h ≥ 0``, ``-h ≥ 0`` with ``λ = σ⁺ − σ⁻``. With no constraints and no
/// equalities at all this is :func:`sos_decompose` (``kind == "sos"``,
/// ``level`` read as its ``basis_degree``).
///
/// An inequality predicate passed in ``equalities`` is refused
/// (``E-SOS-004``). A witness always satisfies strict comparisons strictly:
/// a point of the closure only is not a refutation.
///
/// Raises :exc:`SosError` ``E-SOS-003`` when a rational point of the set has
/// ``expr < 0`` (the exception's ``witness`` attribute maps each variable to
/// its exact value), ``E-SOS-002`` when no certificate was found at the
/// level(s) searched (undecided — raise ``level``; the message says whether
/// the module was found to be Archimedean), ``E-SOS-001``/``E-SOS-004`` on
/// malformed input.
///
/// Example: ``prove_nonneg_on(1 - x**2, [x, y], [1 - x**2 - y**2])`` returns
/// the certificate ``1 - x² = y² + 1·(1 - x² - y²)``.
#[pyfunction]
#[pyo3(name = "prove_nonneg_on", signature = (expr, vars, constraints = None, *, equalities = None, level = None))]
fn py_prove_nonneg_on(
    py: Python<'_>,
    expr: PyRef<PyExpr>,
    vars: Vec<PyRef<PyExpr>>,
    constraints: Option<Vec<PyRef<PyExpr>>>,
    equalities: Option<Vec<PyRef<PyExpr>>>,
    level: Option<u32>,
) -> PyResult<PyPositivityCertificate> {
    same_pool!("prove_nonneg_on"; expr, vars, constraints, equalities);
    let pool_py = expr.pool.clone_ref(py);
    guard_expr_depth(py, &expr)?;
    let var_ids: Vec<ExprId> = vars.iter().map(|v| v.id).collect();
    let cons: Vec<ExprId> = constraints
        .map(|cs| cs.iter().map(|c| c.id).collect())
        .unwrap_or_default();
    let eqs: Vec<ExprId> = equalities
        .map(|cs| cs.iter().map(|c| c.id).collect())
        .unwrap_or_default();
    let opts = CorePutinarOpts::with_level(level);
    let result = {
        let pool = pool_py.borrow(py);
        // RatPoly::from_expr recurses over every constraint, not only `expr`.
        for &id in cons.iter().chain(&eqs) {
            guard_depth(&pool.inner, id)?;
        }
        core_call(|| core_prove_nonneg_on(expr.id, &cons, &eqs, &var_ids, &pool.inner, &opts))
    };
    let (result, side) = result;
    match result {
        Ok(inner) => Ok(PyPositivityCertificate {
            inner,
            pool: pool_py,
        }),
        Err(e) => {
            let negative = matches!(e, CoreSosError::Negative(_));
            let err = sos_error_to_py(e, side);
            if negative {
                let point = {
                    let pool = pool_py.borrow(py);
                    core_nonneg_on_witness(expr.id, &cons, &eqs, &var_ids, &pool.inner)
                };
                if let Ok(Some(point)) = point {
                    let d = PyDict::new(py);
                    for (v, id) in vars.iter().zip(point) {
                        let key = PyExpr {
                            id: v.id,
                            pool: pool_py.clone_ref(py),
                        };
                        let val = PyExpr {
                            id,
                            pool: pool_py.clone_ref(py),
                        };
                        d.set_item(key.into_py_any(py)?, val.into_py_any(py)?)?;
                    }
                    err.value(py).setattr("witness", d)?;
                }
            }
            Err(err)
        }
    }
}

/// Brown-style CAD projection polynomials after eliminating ``elim_var``.
#[pyfunction(name = "cad_project")]
fn py_cad_project(
    py: Python<'_>,
    polys: Vec<PyRef<PyExpr>>,
    elim_var: PyRef<PyExpr>,
) -> PyResult<Vec<PyExpr>> {
    let pool_py = elim_var.pool.clone_ref(py);
    for p in &polys {
        if !p.pool.is(&pool_py) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "cad_project expects all Expr in the same ExprPool",
            ));
        }
    }
    let ids: Vec<ExprId> = polys.iter().map(|e| e.id).collect();
    let bor = pool_py.borrow(py);
    guard_depth_all(&bor.inner, &ids)?;
    guard_depth(&bor.inner, elim_var.id)?;
    let out = core_cad_project(ids.as_slice(), elim_var.id, &bor.inner).map_err(cad_error_to_py)?;
    Ok(out
        .into_iter()
        .map(|id| PyExpr {
            id,
            pool: pool_py.clone_ref(py),
        })
        .collect())
}

#[pyfunction(name = "cad_lift")]
fn py_cad_lift(
    py: Python<'_>,
    polys: Vec<PyRef<PyExpr>>,
    main_var: PyRef<PyExpr>,
) -> PyResult<Vec<PyRootInterval>> {
    let pool_py = main_var.pool.clone_ref(py);
    for p in &polys {
        if !p.pool.is(&pool_py) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "cad_lift expects all Expr in the same ExprPool",
            ));
        }
    }
    let ids: Vec<ExprId> = polys.iter().map(|e| e.id).collect();
    let bor = pool_py.borrow(py);
    guard_depth_all(&bor.inner, &ids)?;
    guard_depth(&bor.inner, main_var.id)?;
    let intervals =
        core_cad_lift(ids.as_slice(), main_var.id, &bor.inner).map_err(cad_error_to_py)?;
    Ok(intervals.into_iter().map(core_interval_to_py).collect())
}

/// Symbolic / parametric Routh–Hurwitz stability analysis.
///
/// Given a characteristic polynomial ``poly`` in the analysis variable ``var``
/// whose coefficients may be symbolic expressions in free parameters, returns a
/// dict with:
///
/// - ``"degree"``: the degree of ``poly`` in ``var``;
/// - ``"first_column"``: the Routh-array first-column entries (top to bottom) as
///   ``Expr`` objects in the parameters;
/// - ``"condition"``: the stability condition as a single predicate ``Expr`` — a
///   conjunction of ``entry > 0`` over the non-trivial first-column entries.
///
/// For example ``s**2 + a*s + b`` yields the condition ``a > 0 ∧ b > 0`` and
/// ``s**3 + a*s**2 + b*s + c`` yields ``a > 0 ∧ a*b - c > 0 ∧ c > 0``.
#[pyfunction(name = "routh_hurwitz")]
fn py_routh_hurwitz(
    py: Python<'_>,
    poly: PyRef<PyExpr>,
    var: PyRef<PyExpr>,
) -> PyResult<Py<PyAny>> {
    let pool_py = poly.pool.clone_ref(py);
    if !var.pool.is(&pool_py) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "routh_hurwitz expects poly and var in the same ExprPool",
        ));
    }
    let rh = {
        let bor = pool_py.borrow(py);
        guard_depth_all(&bor.inner, &[poly.id, var.id])?;
        core_routh_hurwitz(poly.id, var.id, &bor.inner).map_err(cad_error_to_py)?
    };
    let first_column: Vec<Py<PyAny>> = rh
        .first_column
        .iter()
        .map(|&id| {
            PyExpr {
                id,
                pool: pool_py.clone_ref(py),
            }
            .to_py_any(py)
        })
        .collect();
    let condition_id = {
        let bor = pool_py.borrow(py);
        rh.condition_expr(&bor.inner)
    };
    let condition = PyExpr {
        id: condition_id,
        pool: pool_py.clone_ref(py),
    }
    .into_py_any(py)?;
    let d = PyDict::new(py);
    d.set_item("degree", rh.degree)?;
    d.set_item("first_column", first_column)?;
    d.set_item("condition", condition)?;
    d.into_py_any(py)
}

// ---------------------------------------------------------------------------
// PA-5 — Primitive registry Python bindings
// ---------------------------------------------------------------------------

/// Python-visible wrapper around [`PrimitiveRegistry`].
#[pyclass(name = "PrimitiveRegistry")]
struct PyPrimitiveRegistry {
    inner: PrimitiveRegistry,
}

#[pymethods]
impl PyPrimitiveRegistry {
    /// Create a default registry pre-populated with all built-in primitives.
    #[new]
    fn new() -> Self {
        PyPrimitiveRegistry {
            inner: PrimitiveRegistry::default_registry(),
        }
    }

    /// Return a registry pre-populated with Alkahest's built-in primitives.
    #[staticmethod]
    fn default_registry() -> Self {
        PyPrimitiveRegistry {
            inner: PrimitiveRegistry::default_registry(),
        }
    }

    /// Return the capability bitfield for a named primitive as a dict.
    fn capabilities(&self, name: &str) -> std::collections::HashMap<String, bool> {
        let caps = self.inner.capabilities(name);
        [
            ("simplify", caps.contains(Capabilities::SIMPLIFY)),
            ("diff_forward", caps.contains(Capabilities::DIFF_FORWARD)),
            ("diff_reverse", caps.contains(Capabilities::DIFF_REVERSE)),
            ("numeric_f64", caps.contains(Capabilities::NUMERIC_F64)),
            ("numeric_ball", caps.contains(Capabilities::NUMERIC_BALL)),
            ("lower_llvm", caps.contains(Capabilities::LOWER_LLVM)),
            ("lean_theorem", caps.contains(Capabilities::LEAN_THEOREM)),
            ("taylor_model", caps.contains(Capabilities::TAYLOR_MODEL)),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect()
    }

    /// Return True if a primitive with this name is registered.
    fn is_registered(&self, name: &str) -> bool {
        self.inner.is_registered(name)
    }

    /// Return the coverage report as a Markdown string.
    fn coverage_report_markdown(&self) -> String {
        self.inner.coverage_report().to_markdown()
    }

    /// Return the coverage report as a list of dicts.
    fn coverage_report(&self) -> Vec<std::collections::HashMap<String, Py<PyAny>>> {
        Python::attach(|py| {
            self.inner
                .coverage_report()
                .rows
                .into_iter()
                .map(|row| {
                    let caps = row.caps;
                    [
                        ("name", row.name.to_py_any(py)),
                        (
                            "simplify",
                            caps.contains(Capabilities::SIMPLIFY).to_py_any(py),
                        ),
                        (
                            "diff_forward",
                            caps.contains(Capabilities::DIFF_FORWARD).to_py_any(py),
                        ),
                        (
                            "diff_reverse",
                            caps.contains(Capabilities::DIFF_REVERSE).to_py_any(py),
                        ),
                        (
                            "numeric_f64",
                            caps.contains(Capabilities::NUMERIC_F64).to_py_any(py),
                        ),
                        (
                            "numeric_ball",
                            caps.contains(Capabilities::NUMERIC_BALL).to_py_any(py),
                        ),
                        (
                            "lower_llvm",
                            caps.contains(Capabilities::LOWER_LLVM).to_py_any(py),
                        ),
                        (
                            "lean_theorem",
                            caps.contains(Capabilities::LEAN_THEOREM).to_py_any(py),
                        ),
                        // Not implied by `numeric_ball`: ball arithmetic is
                        // pointwise, a Taylor model needs a rule with a
                        // rigorous remainder. Derived by running the
                        // validated evaluator, so it cannot drift from what
                        // `bound_on_box` actually accepts.
                        (
                            "taylor_model",
                            caps.contains(Capabilities::TAYLOR_MODEL).to_py_any(py),
                        ),
                    ]
                    .into_iter()
                    .map(|(k, v)| (k.to_string(), v))
                    .collect()
                })
                .collect()
        })
    }

    fn __repr__(&self) -> String {
        let report = self.inner.coverage_report();
        format!("PrimitiveRegistry({} primitives)", report.rows.len())
    }
}

// ---------------------------------------------------------------------------
// V5-2 — StableHLO/XLA bridge
// ---------------------------------------------------------------------------

/// `alkahest.to_stablehlo(expr, inputs) -> str`
///
/// Lower a symbolic expression to a StableHLO MLIR text module.
///
/// Parameters
/// ----------
/// expr : Expr
///     The expression to lower.
/// inputs : list[Expr]
///     The input variables (become function arguments in order).
/// fn_name : str, optional
///     The MLIR function name (default "alkahest_fn").
///
/// Returns
/// -------
/// str
///     Complete MLIR text module, using only ``stablehlo`` ops.
///
/// Raises
/// ------
/// AlkahestError
///     ``E-STABLEHLO-001`` for a function with no exact StableHLO lowering
///     (``erf``, ``gamma``, ``lambert_w``, ``asinh``, a user function …),
///     ``E-STABLEHLO-002`` for a node with no numeric value (``O(x)``),
///     ``E-STABLEHLO-003`` for a symbol missing from ``inputs``,
///     ``E-STABLEHLO-004`` for an infinite/NaN constant, and
///     ``E-STABLEHLO-005`` for a ``fn_name`` that is not an MLIR identifier.
///     No module is ever returned partially or with a stand-in.
#[pyfunction]
#[pyo3(name = "to_stablehlo")]
#[pyo3(signature = (expr, inputs, fn_name="alkahest_fn"))]
fn py_to_stablehlo(
    py: Python<'_>,
    expr: PyRef<PyExpr>,
    inputs: Vec<PyRef<PyExpr>>,
    fn_name: &str,
) -> PyResult<String> {
    same_pool!("to_stablehlo"; expr, inputs);
    let pool_py = expr.pool.clone_ref(py);
    let pool = pool_py.borrow(py);
    guard_depth(&pool.inner, expr.id)?;
    let input_ids: Vec<ExprId> = inputs.iter().map(|e| e.id).collect();
    // `emit_stablehlo` returns '' on refusal, and that empty string used to be
    // handed back as if it were a module: `to_stablehlo(erf(t), [t])` gave ''
    // with no error. Raise the coded refusal instead.
    core_try_emit_stablehlo(expr.id, &input_ids, fn_name, &pool.inner).map_err(|e| {
        let exc_type = py.get_type::<PyAlkahestError>();
        make_structured_err(py, &exc_type, &e)
    })
}

// ---------------------------------------------------------------------------
// V5-3 — NVPTX JIT backend
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
#[pyclass(name = "CudaCompiledFn")]
struct PyCudaCompiledFn {
    inner: CoreCudaCompiledFn,
}

#[cfg(feature = "cuda")]
#[pymethods]
impl PyCudaCompiledFn {
    #[getter]
    fn ptx(&self) -> &str {
        self.inner.ptx_source()
    }

    #[getter]
    fn n_inputs(&self) -> usize {
        self.inner.n_inputs
    }

    fn __repr__(&self) -> String {
        format!(
            "<CudaCompiledFn n_inputs={} ptx_len={}>",
            self.inner.n_inputs,
            self.inner.ptx.len()
        )
    }

    /// Evaluate the compiled kernel on CUDA device 0 for ``N`` independent points.
    ///
    /// ``inputs`` is a list of length ``n_inputs``.  Each entry is a 1-D sequence
    /// of ``N`` values for that variable (column-major / SoA: one array per
    /// symbolic input).  Returns a Python ``list`` of ``N`` outputs.
    ///
    /// Equivalent to ``call_batch_on(0, inputs)``.
    #[pyo3(name = "call_batch")]
    fn call_batch_py(&self, inputs: &Bound<'_, PyList>) -> PyResult<Vec<f64>> {
        self.eval_on_device(0, inputs)
    }

    /// Evaluate the compiled kernel on a specific CUDA device ordinal.
    ///
    /// Same contract as :meth:`call_batch`, which is this method with
    /// ``device = 0``. The PTX is device-independent — it is generated once and
    /// each device gets its own lazily-loaded module — so the same
    /// ``CudaCompiledFn`` can be driven across every device on the host.
    ///
    /// `alkahest-core` has always been able to target a chosen device
    /// (`CudaCompiledFn::call_batch_on`, exercised by
    /// `nvptx_gpu::nvptx_multi_device_both_3090s`), but the binding only ever
    /// exposed device 0, so on a multi-GPU host every device but the first was
    /// unreachable from Python.
    ///
    /// Raises :class:`CudaError` if *device* is not a valid ordinal on this
    /// host.
    #[pyo3(name = "call_batch_on")]
    fn call_batch_on_py(&self, device: usize, inputs: &Bound<'_, PyList>) -> PyResult<Vec<f64>> {
        self.eval_on_device(device, inputs)
    }
}

#[cfg(feature = "cuda")]
impl PyCudaCompiledFn {
    /// Shared body of `call_batch` / `call_batch_on`: validate the SoA input
    /// columns, then dispatch to the requested device ordinal.
    fn eval_on_device(&self, device: usize, inputs: &Bound<'_, PyList>) -> PyResult<Vec<f64>> {
        if inputs.len() != self.inner.n_inputs {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "expected {} input columns, got {}",
                self.inner.n_inputs,
                inputs.len()
            )));
        }
        let mut cols: Vec<Vec<f64>> = Vec::with_capacity(self.inner.n_inputs);
        for item in inputs.iter() {
            let col: Vec<f64> = item.extract()?;
            cols.push(col);
        }
        let n_pts = if cols.is_empty() { 0 } else { cols[0].len() };
        if cols.iter().any(|c| c.len() != n_pts) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "all input columns must have the same length",
            ));
        }
        let col_refs: Vec<&[f64]> = cols.iter().map(|c| c.as_slice()).collect();
        let mut out = vec![0.0f64; n_pts];
        self.inner
            .call_batch_on(device, &col_refs, &mut out)
            .map_err(|e| {
                Python::attach(|py2| {
                    let exc_type = py2.get_type::<PyCudaError>();
                    make_structured_err(py2, &exc_type, &e)
                })
            })?;
        Ok(out)
    }
}

/// `alkahest.compile_cuda(expr, inputs) -> CudaCompiledFn`
///
/// Compile a symbolic expression to a CUDA GPU kernel targeting the NVPTX
/// backend. Returns a `CudaCompiledFn` object whose `.ptx` attribute contains
/// the generated PTX assembly.
#[cfg(feature = "cuda")]
#[pyfunction]
#[pyo3(name = "compile_cuda")]
fn py_compile_cuda(
    py: Python<'_>,
    expr: PyRef<PyExpr>,
    inputs: &Bound<'_, PyList>,
) -> PyResult<PyCudaCompiledFn> {
    let input_ids: Vec<ExprId> = inputs
        .iter()
        .map(|item| {
            let e = extract_expr_in(&item, &expr.pool, "compile_cuda", "an input")?;
            Ok(e.id)
        })
        .collect::<PyResult<_>>()?;

    let pool_ref = expr.pool.borrow(py);
    let compiled = core_compile_cuda(expr.id, &input_ids, &pool_ref.inner).map_err(|e| {
        Python::attach(|py2| {
            let exc_type = py2.get_type::<PyCudaError>();
            make_structured_err(py2, &exc_type, &e)
        })
    })?;
    drop(pool_ref);

    Ok(PyCudaCompiledFn { inner: compiled })
}

/// `alkahest.cuda_device_count() -> int`
///
/// Number of CUDA devices visible to this process; `0` when none are.
///
/// The valid arguments to :meth:`CudaCompiledFn.call_batch_on` are exactly
/// ``range(cuda_device_count())``. Without this, the only way to discover the
/// range was to launch on an ordinal and catch ``E-CUDA-003`` — the workaround
/// `docs/mdbook/src/gpu.md` had to document while no verified implementation
/// existed.
///
/// Never raises: every "no GPU here" shape (no driver, no device, driver too
/// old) reports `0`, which is the single answer a caller acts on.
#[cfg(feature = "cuda")]
#[pyfunction]
#[pyo3(name = "cuda_device_count")]
fn py_cuda_device_count() -> usize {
    alkahest_core::cuda_device_count()
}

// ---------------------------------------------------------------------------
// V5-11 — Gröbner basis
// ---------------------------------------------------------------------------

#[cfg(feature = "groebner")]
use alkahest_core::{
    dae_index_reduce_ranked, expr_to_gbpoly, expr_to_param_gbpoly, gbpoly_to_expr,
    primary_decomposition, radical as core_ideal_radical, rosenfeld_groebner_parametric,
    rosenfeld_groebner_ranked, DaeIndexReduction, GbPoly, GroebnerBasis, MonomialOrder,
    ParamGbPoly, ParamGroebnerBasis, ParamGroebnerError, ParamPoly, ParametricProlongOpts, QParam,
};

/// A sparse multivariate polynomial over ℚ, as used by the Gröbner machinery.
///
/// A `GbPoly` stores exponent *vectors*, not variable names, so reading one
/// back needs the variable list its exponent slots refer to.  Polynomials
/// handed out by Alkahest carry that list with them (see :meth:`variables`),
/// so :meth:`to_expr` normally takes no arguments; pass `vars` explicitly only
/// for a polynomial built against a different list.
///
/// Attributes
/// ----------
/// is_zero : bool
/// n_vars : int
/// n_terms : int
#[cfg(feature = "groebner")]
#[pyclass(name = "GbPoly")]
struct PyGbPoly {
    inner: GbPoly,
    /// Pool that `var_ids` belong to, when the variable context is known.
    pool: Option<Py<PyExprPool>>,
    /// Variables in the order used for exponent vectors.
    var_ids: Vec<ExprId>,
}

#[cfg(feature = "groebner")]
impl PyGbPoly {
    /// Wrap a core polynomial together with the variable context that names
    /// its exponent slots.
    fn with_ctx(
        py: Python<'_>,
        inner: GbPoly,
        pool: Option<&Py<PyExprPool>>,
        var_ids: &[ExprId],
    ) -> PyGbPoly {
        PyGbPoly {
            inner,
            pool: pool.map(|p| p.clone_ref(py)),
            var_ids: var_ids.to_vec(),
        }
    }
}

/// Resolve the `(pool, var_ids)` pair for an `Expr` conversion: an explicit
/// `vars` argument wins, otherwise the stored context, otherwise an error.
#[cfg(feature = "groebner")]
fn resolve_gb_ctx(
    py: Python<'_>,
    stored_pool: Option<&Py<PyExprPool>>,
    stored_vars: &[ExprId],
    vars: Option<Vec<PyRef<PyExpr>>>,
    what: &str,
) -> PyResult<(Py<PyExprPool>, Vec<ExprId>)> {
    match vars {
        Some(v) if !v.is_empty() => Ok((v[0].pool.clone_ref(py), v.iter().map(|e| e.id).collect())),
        _ => match stored_pool {
            Some(p) => Ok((p.clone_ref(py), stored_vars.to_vec())),
            None => Err(pyo3::exceptions::PyValueError::new_err(format!(
                "{what} carries no variable context; pass vars=[...] naming exponent slots 0, 1, …"
            ))),
        },
    }
}

#[cfg(feature = "groebner")]
#[pymethods]
impl PyGbPoly {
    /// True if this is the zero polynomial.
    #[getter]
    fn is_zero(&self) -> bool {
        self.inner.is_zero()
    }

    /// Number of variables in the ambient ring.
    #[getter]
    fn n_vars(&self) -> usize {
        self.inner.n_vars
    }

    /// Number of non-zero terms.
    #[getter]
    fn n_terms(&self) -> usize {
        self.inner.terms.len()
    }

    /// The variables naming this polynomial's exponent slots, in order.
    ///
    /// Empty when the polynomial carries no variable context — see
    /// :meth:`to_expr`.
    fn variables(&self, py: Python<'_>) -> Vec<PyExpr> {
        match &self.pool {
            None => vec![],
            Some(pool) => self
                .var_ids
                .iter()
                .map(|&id| PyExpr {
                    id,
                    pool: pool.clone_ref(py),
                })
                .collect(),
        }
    }

    /// The terms as ``(exponents, coefficient)`` pairs.
    ///
    /// `exponents` is a tuple of `int` parallel to :meth:`variables`;
    /// `coefficient` is an exact Python `int` or `fractions.Fraction`.
    /// Terms come in ascending exponent-vector order.
    ///
    /// Example::
    ///
    ///     p = alkahest.expr_to_gbpoly(x**2 - 3*y, [x, y])
    ///     p.terms()   # [((0, 1), -3), ((2, 0), 1)]
    fn terms(&self, py: Python<'_>) -> PyResult<Vec<(Py<PyAny>, Py<PyAny>)>> {
        let mut out = Vec::with_capacity(self.inner.terms.len());
        for (exp, coeff) in &self.inner.terms {
            let exps = pyo3::types::PyTuple::new(py, exp.iter().map(|&e| e as u64))?;
            out.push((exps.into_py_any(py)?, rational_to_py(py, coeff)?));
        }
        Ok(out)
    }

    /// Convert back to an :class:`Expr`.
    ///
    /// Parameters
    /// ----------
    /// vars : list[Expr], optional
    ///     Variables naming exponent slots 0, 1, ….  Defaults to
    ///     :meth:`variables`, which is what you want for a polynomial that came
    ///     out of a :class:`GroebnerBasis`, a :class:`RegularChain` or
    ///     :func:`rosenfeld_groebner`.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If no variable context is available, or `vars` names fewer variables
    ///     than the polynomial actually uses.
    ///
    /// Example::
    ///
    ///     gb = alkahest.GroebnerBasis.compute([x**2 - y, x - y], [x, y])
    ///     [g.to_expr() for g in gb]
    #[pyo3(signature = (vars=None))]
    fn to_expr(&self, py: Python<'_>, vars: Option<Vec<PyRef<PyExpr>>>) -> PyResult<PyExpr> {
        same_pool!("GbPoly.to_expr"; self.pool, vars);
        let (pool_py, var_ids) =
            resolve_gb_ctx(py, self.pool.as_ref(), &self.var_ids, vars, "GbPoly")?;
        let id = {
            let pool = pool_py.borrow(py);
            gbpoly_to_expr(&self.inner, &var_ids, &pool.inner)
        };
        match id {
            Some(id) => Ok(PyExpr { id, pool: pool_py }),
            None => Err(pyo3::exceptions::PyValueError::new_err(format!(
                "GbPoly is over {} variables but only {} were named; \
                 pass the full vars list it was built with",
                self.inner.n_vars,
                var_ids.len()
            ))),
        }
    }

    fn __repr__(&self) -> String {
        format!("GbPoly(n_terms={})", self.inner.terms.len())
    }
}

/// `alkahest.expr_to_gbpoly(expr, vars)` — convert a polynomial :class:`Expr`
/// into the :class:`GbPoly` representation.
///
/// The inverse of :meth:`GbPoly.to_expr`.  Exponent slot `i` of the result
/// refers to ``vars[i]``, and the polynomial remembers `vars`, so it can be fed
/// straight to :meth:`GroebnerBasis.reduce`, :meth:`GroebnerBasis.contains` or
/// :meth:`GroebnerBasis.compute_raw`.
///
/// Raises `ValueError` if *expr* is not polynomial in *vars* — a free symbol
/// outside *vars*, a negative or symbolic exponent, or a transcendental call.
///
/// Example::
///
///     p = alkahest.expr_to_gbpoly(x**2 + y**2 - pool.integer(1), [x, y])
///     gb = alkahest.GroebnerBasis.compute_raw([p])
#[cfg(feature = "groebner")]
#[pyfunction]
#[pyo3(name = "expr_to_gbpoly", signature = (expr, vars))]
fn py_expr_to_gbpoly(
    py: Python<'_>,
    expr: PyRef<PyExpr>,
    vars: Vec<PyRef<PyExpr>>,
) -> PyResult<PyGbPoly> {
    same_pool!("expr_to_gbpoly"; expr, vars);
    if vars.is_empty() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "expr_to_gbpoly requires at least one variable",
        ));
    }
    let pool_py = expr.pool.clone_ref(py);
    let var_ids: Vec<ExprId> = vars.iter().map(|v| v.id).collect();
    let inner = {
        let pool = pool_py.borrow(py);
        guard_depth(&pool.inner, expr.id)?;
        expr_to_gbpoly(expr.id, &var_ids, &pool.inner)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?
    };
    Ok(PyGbPoly {
        inner,
        pool: Some(pool_py),
        var_ids,
    })
}

/// A computed Gröbner basis for a polynomial ideal.
///
/// The basis is a **sequence**: it supports `len()`, integer indexing and
/// iteration, yielding its generators as :class:`GbPoly`.  Read the generators
/// back as expressions with :meth:`to_exprs`, or one at a time with
/// :meth:`GbPoly.to_expr` — that is how an elimination ideal (a ``"lex"`` basis,
/// or the differential elimination performed by :func:`rosenfeld_groebner`) is
/// turned into readable relations.
///
/// Attributes
/// ----------
/// order : str
///     Monomial order the generators are reduced under: ``"lex"``, ``"grlex"``
///     or ``"grevlex"``.
///
/// Example::
///
///     gb = alkahest.GroebnerBasis.compute([x**2 + y**2 - one, x - y], [x, y])
///     len(gb)                     # number of generators
///     [g.to_expr() for g in gb]   # generators as Expr
#[cfg(feature = "groebner")]
#[pyclass(name = "GroebnerBasis")]
struct PyGroebnerBasis {
    inner: GroebnerBasis,
    /// Pool used when this basis was computed from expressions (None for bases
    /// returned by `solve()` which had no variable context stored).
    pool: Option<Py<PyExprPool>>,
    /// Variables in the order used for exponent vectors — populated by `compute()`.
    var_ids: Vec<ExprId>,
}

#[cfg(feature = "groebner")]
impl PyGroebnerBasis {
    /// A generator wrapped with this basis's variable context.
    fn wrap(&self, py: Python<'_>, p: GbPoly) -> PyGbPoly {
        PyGbPoly::with_ctx(py, p, self.pool.as_ref(), &self.var_ids)
    }

    /// Accept a `GbPoly` as-is, or convert an `Expr` using this basis's
    /// variable ordering.
    fn coerce_to_gbpoly(&self, py: Python<'_>, p: &Bound<'_, PyAny>) -> PyResult<GbPoly> {
        if let Ok(gbp) = p.cast::<PyGbPoly>() {
            return Ok(gbp.borrow().inner.clone());
        }
        if let Ok(expr) = p.cast::<PyExpr>() {
            let pool_py = self.pool.as_ref().ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err(
                    "GroebnerBasis has no variable context; use GroebnerBasis.compute() to build one that accepts Expr, or pass a GbPoly from expr_to_gbpoly()",
                )
            })?;
            same_pool!("GroebnerBasis"; pool_py, expr.borrow());
            let pool = pool_py.borrow(py);
            guard_depth(&pool.inner, expr.borrow().id)?;
            return expr_to_gbpoly(expr.borrow().id, &self.var_ids, &pool.inner)
                .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()));
        }
        Err(pyo3::exceptions::PyTypeError::new_err(
            "expected a GbPoly or an Expr",
        ))
    }
}

#[cfg(feature = "groebner")]
#[pymethods]
impl PyGroebnerBasis {
    /// Compute a Gröbner basis for the polynomial system `polys = 0` in
    /// the given variables.
    ///
    /// Parameters
    /// ----------
    /// polys : list[Expr]
    ///     Polynomial expressions, each representing ``p(vars) = 0``.
    /// vars : list[Expr]
    ///     Symbolic variables (must be ``Symbol``).
    /// order : str, optional
    ///     Monomial order: ``"lex"`` (default), ``"grevlex"``, or ``"grlex"``.
    ///     ``"grevlex"`` is computed multimodularly: F4 modulo word-size
    ///     primes, lifted by Chinese remaindering and rational reconstruction,
    ///     and verified over ℚ before it is returned (Buchberger over ℚ is the
    ///     fallback, and the engine for ``"grlex"``). When ``"lex"`` is
    ///     requested and the ideal is 0-dimensional, the grevlex basis is
    ///     converted by FGLM (modular, verified exactly) — much faster than
    ///     direct lex Buchberger for 3+ variable systems.
    /// params : list[Expr], optional
    ///     Symbols to put in the **coefficient field** rather than the ring
    ///     (M9).  With ``params`` the computation runs in ``Q(params)[vars]``
    ///     instead of ``Q[vars, params]``, and the return type is a
    ///     :class:`ParametricGroebnerBasis` — the same sequence protocol, plus
    ///     :meth:`~ParametricGroebnerBasis.conditions` and
    ///     :meth:`~ParametricGroebnerBasis.specialize`.  That class is
    ///     experimental; :class:`GroebnerBasis` is unchanged when ``params`` is
    ///     omitted or empty.
    /// certify : bool, optional
    ///     If true, a ``"grevlex"`` or ``"lex"`` basis that would be
    ///     ``"probabilistic"`` is proved to be the basis of exactly the input
    ///     ideal, at the cost of one more multimodular run on the homogenised
    ///     system, and :attr:`proof_status` is ``"proved"`` (see there). A
    ///     basis that fails the proof is recomputed exactly. Default false.
    ///     Not supported together with ``params``.
    /// verify : str, optional
    ///     How a multimodular basis is checked before it is returned.
    ///     ``"exact"`` (the default) checks it over ℚ: see
    ///     :attr:`proof_status`. ``"modular"`` is **weaker** and opt-in: no
    ///     check over ℚ at all; the lifted basis must instead agree with the
    ///     modular basis at three further random primes that were not used to
    ///     reconstruct it (the check Giac and Groebner.jl make by default), and
    ///     :attr:`proof_status` is ``"probabilistic_modular"``. It skips the
    ///     exact verification, which dominates on systems such as katsura-8.
    ///     Not supported together with ``certify=True`` (whose proof needs the
    ///     exact check) or ``params``.
    ///
    /// Example::
    ///
    ///     # parameters as ring variables — a is a 3rd variable
    ///     gb = alkahest.GroebnerBasis.compute([a*x - y, x + y - one], [x, y, a])
    ///     # parameters in the coefficient field
    ///     gb = alkahest.GroebnerBasis.compute([a*x - y, x + y - one], [x, y], params=[a])
    #[staticmethod]
    #[pyo3(signature = (polys, vars, order=None, params=None, certify=false, verify=None))]
    fn compute(
        py: Python<'_>,
        polys: Vec<PyRef<PyExpr>>,
        vars: Vec<PyRef<PyExpr>>,
        order: Option<&str>,
        params: Option<Vec<PyRef<PyExpr>>>,
        certify: bool,
        verify: Option<&str>,
    ) -> PyResult<Py<PyAny>> {
        same_pool!("GroebnerBasis.compute"; polys, vars, params);
        let verification = match verify {
            None | Some("exact") => alkahest_core::GroebnerVerification::Exact,
            Some("modular") => alkahest_core::GroebnerVerification::Modular,
            Some(other) => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "GroebnerBasis.compute: verify must be \"exact\" or \"modular\", not {other:?}"
                )))
            }
        };
        let modular = verification == alkahest_core::GroebnerVerification::Modular;
        if modular && certify {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "GroebnerBasis.compute: certify=True needs the exact check; \
                 it is not supported with verify=\"modular\"",
            ));
        }
        if let Some(params) = params {
            if !params.is_empty() {
                if certify {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "GroebnerBasis.compute: certify is not supported with params",
                    ));
                }
                if modular {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "GroebnerBasis.compute: verify=\"modular\" is not supported with params",
                    ));
                }
                let basis = PyParamGroebnerBasis::build(py, polys, vars, params, order)?;
                return Py::new(py, basis)?.into_py_any(py);
            }
        }
        if polys.is_empty() || vars.is_empty() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "GroebnerBasis.compute requires at least one polynomial and one variable",
            ));
        }
        let pool_py = polys[0].pool.clone_ref(py);
        let pool = pool_py.borrow(py);
        let var_ids: Vec<ExprId> = vars.iter().map(|v| v.id).collect();
        let mut gb_polys = Vec::with_capacity(polys.len());
        for p in &polys {
            guard_depth(&pool.inner, p.id)?;
            let gbp = expr_to_gbpoly(p.id, &var_ids, &pool.inner)
                .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
            gb_polys.push(gbp);
        }
        drop(pool);
        let parsed_order = order
            .and_then(MonomialOrder::from_str)
            .unwrap_or(MonomialOrder::Lex);
        // GIL released for the core call; see `py_integrate`.
        // Budgeted: a basis stopped part-way is not a basis of anything, so a
        // trip raises `BudgetExceededError` instead of returning it.
        let inner = py
            .detach(move || match (parsed_order, certify) {
                (MonomialOrder::Lex, false) if modular => {
                    GroebnerBasis::try_compute_lex_with_verification(gb_polys, verification)
                }
                (other, false) if modular => {
                    GroebnerBasis::try_compute_with_verification(gb_polys, other, verification)
                }
                (MonomialOrder::Lex, false) => GroebnerBasis::try_compute_lex(gb_polys),
                (MonomialOrder::Lex, true) => GroebnerBasis::try_compute_lex_certified(gb_polys),
                (other, false) => GroebnerBasis::try_compute(gb_polys, other),
                (other, true) => GroebnerBasis::try_compute_certified(gb_polys, other),
            })
            .map_err(budget_trip_into_py)?;
        Py::new(
            py,
            PyGroebnerBasis {
                inner,
                pool: Some(pool_py),
                var_ids,
            },
        )?
        .into_py_any(py)
    }

    /// Gröbner basis via a signature-based (F5-family) algorithm.
    ///
    /// Same reduced basis as :meth:`compute`, by a different engine: the
    /// inputs are processed incrementally with module signatures, and the
    /// syzygy and rewrite criteria discard most S-pairs that would reduce to
    /// zero. It runs in exact rational arithmetic; :meth:`compute` (which is
    /// multimodular under ``"grevlex"``) is the faster default on larger
    /// systems. Under ``"lex"`` a zero-dimensional ideal goes through grevlex
    /// and FGLM.
    ///
    /// Parameters
    /// ----------
    /// polys, vars
    ///     Same as :meth:`compute`.
    /// order : str, optional
    ///     Monomial order: ``"lex"`` (default), ``"grevlex"``, or ``"grlex"``.
    #[staticmethod]
    #[pyo3(signature = (polys, vars, order=None))]
    fn compute_f5(
        py: Python<'_>,
        polys: Vec<PyRef<PyExpr>>,
        vars: Vec<PyRef<PyExpr>>,
        order: Option<&str>,
    ) -> PyResult<PyGroebnerBasis> {
        same_pool!("GroebnerBasis.compute_f5"; polys, vars);
        if polys.is_empty() || vars.is_empty() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "GroebnerBasis.compute_f5 requires at least one polynomial and one variable",
            ));
        }
        let pool_py = polys[0].pool.clone_ref(py);
        let pool = pool_py.borrow(py);
        let var_ids: Vec<ExprId> = vars.iter().map(|v| v.id).collect();
        let mut gb_polys = Vec::with_capacity(polys.len());
        for p in &polys {
            guard_depth(&pool.inner, p.id)?;
            let gbp = expr_to_gbpoly(p.id, &var_ids, &pool.inner)
                .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
            gb_polys.push(gbp);
        }
        drop(pool);
        let parsed_order = order
            .and_then(MonomialOrder::from_str)
            .unwrap_or(MonomialOrder::Lex);
        let inner = py
            .detach(move || GroebnerBasis::try_compute_f5(gb_polys, parsed_order))
            .map_err(budget_trip_into_py)?;
        Ok(PyGroebnerBasis {
            inner,
            pool: Some(pool_py),
            var_ids,
        })
    }

    /// Low-level entry point that accepts already-converted ``GbPoly`` objects,
    /// bypassing the :func:`expr_to_gbpoly` conversion. Useful when the
    /// polynomial representation is already known (e.g., from ``MultiPoly``
    /// reconstruction).
    ///
    /// The variable context of the *first* input polynomial, if it has one, is
    /// carried onto the resulting basis, so a basis built from
    /// :func:`expr_to_gbpoly` output stays readable via :meth:`to_exprs`.
    ///
    /// Parameters
    /// ----------
    /// gb_polys : list[GbPoly]
    ///     Already-converted polynomial objects.
    /// order : str, optional
    ///     Monomial order: ``"lex"`` (default), ``"grevlex"``, or ``"grlex"``.
    ///     The same grevlex-then-FGLM strategy is applied for ``"lex"``.
    #[staticmethod]
    #[pyo3(signature = (gb_polys, order=None))]
    fn compute_raw(
        py: Python<'_>,
        gb_polys: Vec<PyRef<PyGbPoly>>,
        order: Option<&str>,
    ) -> PyResult<PyGroebnerBasis> {
        if gb_polys.is_empty() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "GroebnerBasis.compute_raw requires at least one GbPoly",
            ));
        }
        let pool = gb_polys[0].pool.as_ref().map(|p| p.clone_ref(py));
        let var_ids = gb_polys[0].var_ids.clone();
        let raw: Vec<GbPoly> = gb_polys.iter().map(|p| p.inner.clone()).collect();
        let parsed_order = order
            .and_then(MonomialOrder::from_str)
            .unwrap_or(MonomialOrder::Lex);
        let inner = py
            .detach(move || match parsed_order {
                MonomialOrder::Lex => GroebnerBasis::try_compute_lex(raw),
                other => GroebnerBasis::try_compute(raw, other),
            })
            .map_err(budget_trip_into_py)?;
        Ok(PyGroebnerBasis {
            inner,
            pool,
            var_ids,
        })
    }

    /// The monomial order the generators are reduced under.
    #[getter]
    fn order(&self) -> &'static str {
        self.inner.order().as_str()
    }

    /// How sure this basis is of being the basis of the ideal you asked about:
    /// ``"proved"``, ``"probabilistic"`` or, only when asked for with
    /// ``verify="modular"``, ``"probabilistic_modular"``. Read-only.
    ///
    /// ``"proved"``
    ///     The generators are the reduced Gröbner basis of exactly the input
    ///     ideal *I*. Every exact route gives this: Buchberger (``"grlex"``,
    ///     positive-dimensional ``"lex"``, the fallback), :meth:`compute_f5`, and
    ///     the multimodular engine on **homogeneous** input, where the check over
    ///     ℚ and the Hilbert function force equality (Arnold 2003, Thm 7.1).
    ///
    /// ``"probabilistic"``
    ///     The multimodular engine on **inhomogeneous** input, and a ``"lex"``
    ///     basis converted from it by FGLM (the conversion is itself checked
    ///     exactly, so it is as sure as the grevlex basis it started from).
    ///     Proved over ℚ: the generators *B* are a reduced Gröbner basis and
    ///     *I* ⊆ ⟨B⟩. Not proved: ⟨B⟩ ⊆ *I*.
    ///
    /// Failure model for ``"probabilistic"``: since *I* ⊆ ⟨B⟩, equal leading terms
    /// would give equal ideals, so ⟨B⟩ ≠ *I* needs the two primes whose full F4
    /// runs fixed the shape of *B* (each drawn independently from the ≈5·10⁷
    /// primes in [2³⁰, 2³¹)) to be unlucky in the same way. Unlucky primes divide a fixed
    /// non-zero integer depending only on the input, so with *k* of them the
    /// chance is of order (k / 5·10⁷)². No input can arrange it in advance, since
    /// the primes are drawn after the input is fixed.
    ///
    /// What that means in use: ``contains(p) == False`` is proved, because
    /// *p* ∉ ⟨B⟩ implies *p* ∉ *I*; ``contains(p) == True`` is as sure as the
    /// basis. Every zero of *B* is a zero of *I*, but *I* could have more.
    ///
    /// The basis ``{1}`` is ``"proved"`` by a separate homogenised run, because
    /// the check over ℚ tells it nothing. In the rare case that run is
    /// inconclusive a ``"grevlex"`` ``{1}`` stays ``"probabilistic"``.
    ///
    /// ``compute(..., certify=True)`` turns a ``"probabilistic"`` basis into a
    /// ``"proved"`` one. It runs the multimodular engine once more on the
    /// homogenised system, whose result is proved by the Hilbert-function
    /// argument above. The dehomogenised leading monomials of that basis
    /// generate the leading ideal of *I*, and *B* is the basis of *I* exactly
    /// when each of its leading monomials is divisible by one of them, because
    /// *I* ⊆ ⟨B⟩ is already proved. If that homogenised run is inconclusive the
    /// basis stays ``"probabilistic"``.
    ///
    /// ``"probabilistic_modular"``
    ///     Only from ``compute(..., verify="modular")``, and weaker than
    ///     ``"probabilistic"``: **nothing** is checked over ℚ. The generators
    ///     agree, coefficient by coefficient, with the reduced Gröbner basis of
    ///     the input modulo three random primes from [2³⁰, 2³¹) that played no
    ///     part in reconstructing them. A wrong basis passes only if all three
    ///     divide one fixed non-zero numerator of *h* bits, a chance below
    ///     (h / 1.5·10⁹)³, or if a check prime is unlucky in just the way the
    ///     basis is wrong. Neither that the generators form a Gröbner basis nor
    ///     that they lie in the ideal is proved; this applies even to
    ///     homogeneous input. A basis ``{1}`` is still proved separately.
    ///
    /// :meth:`compute_f5` and ``order="grlex"`` are proved at the cost of speed.
    /// See also :func:`alkahest.solve_proof_status`.
    #[getter]
    fn proof_status(&self) -> &'static str {
        self.inner.proof_status().as_str()
    }

    /// Pickle support: exact generators, order, proof status, and the
    /// variables (as `Expr`s, in the pool scheme of `alkahest._pickle`).
    fn __reduce__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let mut gens = Vec::with_capacity(self.inner.generators().len());
        for g in self.inner.generators() {
            let mut terms = Vec::with_capacity(g.terms.len());
            for (exps, c) in &g.terms {
                let coeff = bigint::fraction_to_py(py, c.numer(), c.denom())?;
                terms.push((exps.clone(), coeff));
            }
            gens.push((g.n_vars, terms));
        }
        let vars: Vec<PyExpr> = match &self.pool {
            Some(pool) => self
                .var_ids
                .iter()
                .map(|&id| PyExpr {
                    id,
                    pool: pool.clone_ref(py),
                })
                .collect(),
            None => Vec::new(),
        };
        let helper = py
            .import("alkahest._pickle")?
            .getattr("_unpickle_groebner")?;
        let args = (
            gens,
            self.inner.order().as_str(),
            self.inner.proof_status().as_str(),
            self.pool.as_ref().map(|p| p.clone_ref(py)),
            vars,
        );
        (helper, args).into_py_any(py)
    }

    /// Rebuild a basis pickled by `__reduce__`. Private.
    #[staticmethod]
    #[pyo3(signature = (gens, order, proof_status, pool, vars))]
    #[allow(clippy::type_complexity)]
    fn _from_pickle(
        gens: Vec<(usize, Vec<(Vec<u32>, Bound<'_, PyAny>)>)>,
        order: &str,
        proof_status: &str,
        pool: Option<Py<PyExprPool>>,
        vars: Vec<PyExpr>,
    ) -> PyResult<PyGroebnerBasis> {
        let order = MonomialOrder::from_str(order)
            .ok_or_else(|| PyValueError::new_err("pickled GroebnerBasis has an unknown order"))?;
        let status = match proof_status {
            "proved" => alkahest_core::GroebnerProofStatus::Proved,
            "probabilistic" => alkahest_core::GroebnerProofStatus::Probabilistic,
            "probabilistic_modular" => alkahest_core::GroebnerProofStatus::ProbabilisticModular,
            other => {
                return Err(PyValueError::new_err(format!(
                    "pickled GroebnerBasis has an unknown proof status {other:?}"
                )))
            }
        };
        let same_pool = match &pool {
            Some(p) => vars.iter().all(|v| v.pool.is(p)),
            None => vars.is_empty(),
        };
        if !same_pool {
            return Err(PyValueError::new_err(
                "pickled GroebnerBasis variables are not in its pool",
            ));
        }
        let mut generators = Vec::with_capacity(gens.len());
        for (n_vars, terms) in gens {
            let mut map = std::collections::BTreeMap::new();
            for (exps, coeff) in terms {
                let c = bigint::rational_from_py(&coeff)?.ok_or_else(|| {
                    PyValueError::new_err("pickled GroebnerBasis coefficient is not exact")
                })?;
                if exps.len() != n_vars || c == 0 {
                    return Err(PyValueError::new_err(
                        "pickled GroebnerBasis has a malformed term",
                    ));
                }
                map.insert(exps, c);
            }
            generators.push(GbPoly { terms: map, n_vars });
        }
        Ok(PyGroebnerBasis {
            inner: GroebnerBasis::from_parts(generators, order, status),
            pool,
            var_ids: vars.iter().map(|v| v.id).collect(),
        })
    }

    /// The elimination ideal `I ∩ k[remaining vars]`, as a `GroebnerBasis`.
    ///
    /// Drops every generator whose support mentions one of *vars*.  Under a
    /// ``"lex"`` basis with the eliminated variables ordered **first**, what is
    /// left is a Gröbner basis for the elimination ideal — the relations among
    /// the remaining variables alone.  Read them with :meth:`to_exprs`.
    ///
    /// The basis must know its variable ordering; *vars* must be among
    /// :meth:`variables`.
    ///
    /// This is the implicitization move: parametrize a curve or surface, then
    /// eliminate the parameters.
    ///
    /// Example::
    ///
    ///     # Implicitize (t, t**2): eliminate t from {x - t, y - t**2}
    ///     gb = alkahest.GroebnerBasis.compute([x - t, y - t**2], [t, x, y])
    ///     gb.eliminate([t]).to_exprs()   # [((y * -1) + x^2)]  i.e. y = x**2
    fn eliminate(&self, py: Python<'_>, vars: Vec<PyRef<PyExpr>>) -> PyResult<PyGroebnerBasis> {
        same_pool!("GroebnerBasis.eliminate"; self.pool, vars);
        if self.pool.is_none() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "GroebnerBasis has no variable context; use GroebnerBasis.compute() to build one that can eliminate",
            ));
        }
        let mut indices = Vec::with_capacity(vars.len());
        for v in &vars {
            match self.var_ids.iter().position(|&id| id == v.id) {
                Some(i) => indices.push(i),
                None => {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "eliminate() was given a variable this basis is not written over; \
                         see GroebnerBasis.variables()",
                    ))
                }
            }
        }
        Ok(PyGroebnerBasis {
            inner: self.inner.eliminate(&indices),
            pool: self.pool.as_ref().map(|p| p.clone_ref(py)),
            var_ids: self.var_ids.clone(),
        })
    }

    /// The variables naming exponent slots 0, 1, … of the generators.
    ///
    /// Empty when the basis carries no variable context (a basis built by
    /// :meth:`compute_raw` from context-free polynomials).
    fn variables(&self, py: Python<'_>) -> Vec<PyExpr> {
        match &self.pool {
            None => vec![],
            Some(pool) => self
                .var_ids
                .iter()
                .map(|&id| PyExpr {
                    id,
                    pool: pool.clone_ref(py),
                })
                .collect(),
        }
    }

    /// The basis generators as :class:`GbPoly`, interreduced and monic.
    ///
    /// Equivalent to ``list(basis)``.
    fn polynomials(&self, py: Python<'_>) -> Vec<PyGbPoly> {
        self.inner
            .generators()
            .iter()
            .map(|p| self.wrap(py, p.clone()))
            .collect()
    }

    /// The basis generators as :class:`Expr`, each meaning ``g = 0``.
    ///
    /// This is the read path for elimination: with a ``"lex"`` basis, the
    /// generators free of the eliminated variables are the eliminated
    /// relations.
    ///
    /// Parameters
    /// ----------
    /// vars : list[Expr], optional
    ///     Override the stored variable ordering — see :meth:`GbPoly.to_expr`.
    ///
    /// Example::
    ///
    ///     gb = alkahest.GroebnerBasis.compute([x**2 + y**2 - one, x - y], [x, y])
    ///     gb.to_exprs()
    #[pyo3(signature = (vars=None))]
    fn to_exprs(&self, py: Python<'_>, vars: Option<Vec<PyRef<PyExpr>>>) -> PyResult<Vec<PyExpr>> {
        same_pool!("GroebnerBasis.to_exprs"; self.pool, vars);
        let (pool_py, var_ids) =
            resolve_gb_ctx(py, self.pool.as_ref(), &self.var_ids, vars, "GroebnerBasis")?;
        let ids: Option<Vec<ExprId>> = {
            let pool = pool_py.borrow(py);
            self.inner
                .generators()
                .iter()
                .map(|g| gbpoly_to_expr(g, &var_ids, &pool.inner))
                .collect()
        };
        match ids {
            Some(ids) => Ok(ids
                .into_iter()
                .map(|id| PyExpr {
                    id,
                    pool: pool_py.clone_ref(py),
                })
                .collect()),
            None => Err(pyo3::exceptions::PyValueError::new_err(format!(
                "basis is over more variables than the {} named; \
                 pass the full vars list it was built with",
                var_ids.len()
            ))),
        }
    }

    /// Reduce a polynomial modulo this basis and return the remainder.
    ///
    /// Accepts a :class:`GbPoly` or an :class:`Expr`; passing an ``Expr``
    /// requires the basis to know its variable ordering (see
    /// :meth:`variables`).  The remainder is a :class:`GbPoly` — call
    /// :meth:`GbPoly.to_expr` on it to read it back.  It is zero exactly when
    /// :meth:`contains` is true.
    fn reduce(&self, py: Python<'_>, p: &Bound<'_, PyAny>) -> PyResult<PyGbPoly> {
        let poly = self.coerce_to_gbpoly(py, p)?;
        Ok(self.wrap(py, self.inner.reduce(&poly)))
    }

    /// Test membership.  Accepts either a ``GbPoly`` or an ``Expr``; when
    /// passing an ``Expr`` the basis must have been created via ``compute()``
    /// so that the variable order is known.
    fn contains(&self, py: Python<'_>, p: &Bound<'_, PyAny>) -> PyResult<bool> {
        let poly = self.coerce_to_gbpoly(py, p)?;
        Ok(self.inner.contains(&poly))
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    /// Generator `i` as a :class:`GbPoly`; negative indices count from the end.
    fn __getitem__(&self, py: Python<'_>, index: isize) -> PyResult<PyGbPoly> {
        let n = self.inner.len() as isize;
        let i = if index < 0 { index + n } else { index };
        if i < 0 || i >= n {
            return Err(pyo3::exceptions::PyIndexError::new_err(
                "GroebnerBasis index out of range",
            ));
        }
        Ok(self.wrap(py, self.inner.generators()[i as usize].clone()))
    }

    /// Iterate over the generators as :class:`GbPoly`.
    fn __iter__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let list = pyo3::types::PyList::empty(py);
        for p in self.inner.generators() {
            list.append(Py::new(py, self.wrap(py, p.clone()))?)?;
        }
        list.as_any().try_iter()?.into_py_any(py)
    }

    fn __repr__(&self) -> String {
        format!("GroebnerBasis(n_generators={})", self.inner.len())
    }
}

// ---------------------------------------------------------------------------
// M9 — Gröbner bases over the coefficient field Q(params)
// ---------------------------------------------------------------------------

#[cfg(feature = "groebner")]
fn param_groebner_error_to_py(e: ParamGroebnerError) -> PyErr {
    Python::attach(|py| {
        if let ParamGroebnerError::Budget(trip) = &e {
            let exc_type = py.get_type::<PyBudgetExceededError>();
            return make_structured_err(py, &exc_type, trip);
        }
        let exc_type = py.get_type::<PyParamGroebnerError>();
        make_structured_err(py, &exc_type, &e)
    })
}

/// `ParamPoly` → `Expr` over the parameter symbols.
#[cfg(feature = "groebner")]
fn parampoly_to_expr(p: &ParamPoly, params: &[ExprId], pool: &ExprPool) -> Option<ExprId> {
    let mut terms: Vec<ExprId> = Vec::with_capacity(p.terms.len());
    for (exp, coeff) in &p.terms {
        let mut factors: Vec<ExprId> = Vec::new();
        for (i, &e) in exp.iter().enumerate() {
            if e == 0 {
                continue;
            }
            let v = *params.get(i)?;
            factors.push(if e == 1 {
                v
            } else {
                pool.pow(v, pool.integer(e))
            });
        }
        if factors.is_empty() || *coeff != 1 {
            factors.insert(0, pool.integer(coeff.clone()));
        }
        terms.push(if factors.len() == 1 {
            factors[0]
        } else {
            pool.mul(factors)
        });
    }
    Some(match terms.len() {
        0 => pool.integer(0_i32),
        1 => terms[0],
        _ => pool.add(terms),
    })
}

/// `QParam` → `Expr`, as `num` or `num * den**-1`.
#[cfg(feature = "groebner")]
fn qparam_to_expr(c: &QParam, params: &[ExprId], pool: &ExprPool) -> Option<ExprId> {
    let num = parampoly_to_expr(c.numerator(), params, pool)?;
    if c.denominator().is_one() {
        return Some(num);
    }
    let den = parampoly_to_expr(c.denominator(), params, pool)?;
    let inv = pool.pow(den, pool.integer(-1_i32));
    Some(pool.mul(vec![num, inv]))
}

/// `ParamGbPoly` → `Expr`: the variables carry exponents, the parameters ride
/// in the coefficients.
#[cfg(feature = "groebner")]
fn paramgbpoly_to_expr(
    p: &ParamGbPoly,
    vars: &[ExprId],
    params: &[ExprId],
    pool: &ExprPool,
) -> Option<ExprId> {
    let mut terms: Vec<ExprId> = Vec::with_capacity(p.terms.len());
    for (exp, coeff) in &p.terms {
        let c = qparam_to_expr(coeff, params, pool)?;
        let mut factors: Vec<ExprId> = Vec::new();
        for (i, &e) in exp.iter().enumerate() {
            if e == 0 {
                continue;
            }
            let v = *vars.get(i)?;
            factors.push(if e == 1 {
                v
            } else {
                pool.pow(v, pool.integer(e))
            });
        }
        if factors.is_empty() || !coeff.is_one() {
            factors.insert(0, c);
        }
        terms.push(if factors.len() == 1 {
            factors[0]
        } else {
            pool.mul(factors)
        });
    }
    Some(match terms.len() {
        0 => pool.integer(0_i32),
        1 => terms[0],
        _ => pool.add(terms),
    })
}

/// A polynomial in the ring variables whose coefficients are rational
/// functions of the parameters.
///
/// The parametric counterpart of :class:`GbPoly`: exponent slots name the
/// *variables* only, because the parameters live in the coefficient field.
/// Read it back with :meth:`to_expr` exactly as you would a :class:`GbPoly`.
///
/// Attributes
/// ----------
/// is_zero : bool
/// n_vars : int
/// n_params : int
/// n_terms : int
#[cfg(feature = "groebner")]
#[pyclass(name = "ParametricGbPoly")]
struct PyParamGbPoly {
    inner: ParamGbPoly,
    pool: Option<Py<PyExprPool>>,
    var_ids: Vec<ExprId>,
    param_ids: Vec<ExprId>,
}

#[cfg(feature = "groebner")]
impl PyParamGbPoly {
    fn with_ctx(
        py: Python<'_>,
        inner: ParamGbPoly,
        pool: Option<&Py<PyExprPool>>,
        var_ids: &[ExprId],
        param_ids: &[ExprId],
    ) -> PyParamGbPoly {
        PyParamGbPoly {
            inner,
            pool: pool.map(|p| p.clone_ref(py)),
            var_ids: var_ids.to_vec(),
            param_ids: param_ids.to_vec(),
        }
    }

    fn require_pool(&self, what: &str) -> PyResult<&Py<PyExprPool>> {
        self.pool.as_ref().ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "{what} carries no variable context; rebuild it with \
                 ParametricGroebnerBasis.compute()"
            ))
        })
    }
}

#[cfg(feature = "groebner")]
#[pymethods]
impl PyParamGbPoly {
    /// True if this is the zero polynomial.
    #[getter]
    fn is_zero(&self) -> bool {
        self.inner.is_zero()
    }

    /// Number of ring variables.
    #[getter]
    fn n_vars(&self) -> usize {
        self.inner.n_vars
    }

    /// Number of parameters in the coefficient field.
    #[getter]
    fn n_params(&self) -> usize {
        self.inner.n_params
    }

    /// Number of non-zero terms.
    #[getter]
    fn n_terms(&self) -> usize {
        self.inner.n_terms()
    }

    /// The variables naming exponent slots 0, 1, ….
    fn variables(&self, py: Python<'_>) -> Vec<PyExpr> {
        match &self.pool {
            None => vec![],
            Some(pool) => self
                .var_ids
                .iter()
                .map(|&id| PyExpr {
                    id,
                    pool: pool.clone_ref(py),
                })
                .collect(),
        }
    }

    /// The parameters of the coefficient field, in order.
    fn parameters(&self, py: Python<'_>) -> Vec<PyExpr> {
        match &self.pool {
            None => vec![],
            Some(pool) => self
                .param_ids
                .iter()
                .map(|&id| PyExpr {
                    id,
                    pool: pool.clone_ref(py),
                })
                .collect(),
        }
    }

    /// The terms as ``(exponents, coefficient)`` pairs.
    ///
    /// `exponents` is a tuple of `int` parallel to :meth:`variables`;
    /// `coefficient` is an :class:`Expr` in the parameters — a rational
    /// function, not necessarily a polynomial.  That is the whole difference
    /// from :meth:`GbPoly.terms`, whose coefficients are numbers.
    fn terms(&self, py: Python<'_>) -> PyResult<Vec<(Py<PyAny>, PyExpr)>> {
        let pool_py = self.require_pool("ParametricGbPoly")?.clone_ref(py);
        let mut out = Vec::with_capacity(self.inner.terms.len());
        {
            let pool = pool_py.borrow(py);
            for (exp, coeff) in &self.inner.terms {
                let exps = pyo3::types::PyTuple::new(py, exp.iter().map(|&e| e as u64))?;
                let id = qparam_to_expr(coeff, &self.param_ids, &pool.inner).ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err(
                        "coefficient mentions more parameters than were named",
                    )
                })?;
                out.push((
                    exps.into_py_any(py)?,
                    PyExpr {
                        id,
                        pool: pool_py.clone_ref(py),
                    },
                ));
            }
        }
        Ok(out)
    }

    /// Convert back to an :class:`Expr`, coefficients and all.
    ///
    /// Denominators appear as ``den**-1`` factors, so the result is a rational
    /// expression in the parameters and a polynomial in the variables.
    ///
    /// Example::
    ///
    ///     gb = alkahest.GroebnerBasis.compute([a*x - y, x + y - 1], [x, y], params=[a])
    ///     [g.to_expr() for g in gb]
    fn to_expr(&self, py: Python<'_>) -> PyResult<PyExpr> {
        let pool_py = self.require_pool("ParametricGbPoly")?.clone_ref(py);
        let id = {
            let pool = pool_py.borrow(py);
            paramgbpoly_to_expr(&self.inner, &self.var_ids, &self.param_ids, &pool.inner)
        };
        match id {
            Some(id) => Ok(PyExpr { id, pool: pool_py }),
            None => Err(pyo3::exceptions::PyValueError::new_err(
                "polynomial is over more variables or parameters than were named",
            )),
        }
    }

    /// Substitute rational values for the parameters, giving a :class:`GbPoly`.
    ///
    /// Raises `ParamGroebnerError` (``E-PARAMGB-004``) when a coefficient has a
    /// pole at that point.
    fn specialize(&self, py: Python<'_>, values: Vec<Bound<'_, PyAny>>) -> PyResult<PyGbPoly> {
        let vals = values
            .iter()
            .map(py_to_rational)
            .collect::<PyResult<Vec<Rational>>>()?;
        if vals.len() != self.inner.n_params {
            return Err(param_groebner_error_to_py(ParamGroebnerError::WrongArity {
                expected: self.inner.n_params,
                got: vals.len(),
            }));
        }
        let p = self.inner.specialize(&vals).ok_or_else(|| {
            param_groebner_error_to_py(ParamGroebnerError::Degenerate { vanishing: vec![] })
        })?;
        Ok(PyGbPoly::with_ctx(py, p, self.pool.as_ref(), &self.var_ids))
    }

    fn __repr__(&self) -> String {
        format!(
            "ParametricGbPoly(n_terms={}, n_params={})",
            self.inner.n_terms(),
            self.inner.n_params
        )
    }
}

/// A Gröbner basis computed with the parameters in the **coefficient field**.
///
/// `GroebnerBasis.compute(polys, vars)` puts everything in `Q[vars]`, so a
/// parameter has to be declared as one more ring variable; the elimination then
/// runs in `Q[vars, params]`.  Here the parameters are moved into `Q(params)`
/// instead: they never enter the monomial order, never generate S-pairs, and
/// never enlarge the staircase.  For differential elimination — reading the
/// input-output equations of an ODE model out of a state elimination — that is
/// the difference between a computation that finishes and one that does not.
///
/// The object is a **sequence** of :class:`ParametricGbPoly`, like
/// :class:`GroebnerBasis`, and supports the same `len()` / indexing /
/// iteration / :meth:`to_exprs` / :meth:`eliminate` read path.
///
/// **The result is generic.** A leading coefficient can be a non-zero element
/// of `Q(params)` and still vanish for particular parameter values, and there
/// the basis says nothing. :meth:`conditions` lists the polynomials whose
/// non-vanishing was assumed; the basis holds at exactly the parameter points
/// where none of them vanishes. :meth:`specialize` refuses on the rest rather
/// than returning something that is not a basis.
///
/// Attributes
/// ----------
/// order : str
///     Monomial order: ``"lex"``, ``"grlex"`` or ``"grevlex"``.
/// n_params : int
///     Number of parameters in the coefficient field.
///
/// Example::
///
///     gb = alkahest.GroebnerBasis.compute([a*x - y, x + y - one], [x, y], params=[a])
///     [g.to_expr() for g in gb]        # coefficients are rational in `a`
///     [c for c in gb.conditions()]     # [a + 1] — the basis is silent at a = -1
///     gb.specialize([3])               # an ordinary GroebnerBasis over ℚ
#[cfg(feature = "groebner")]
#[pyclass(name = "ParametricGroebnerBasis")]
struct PyParamGroebnerBasis {
    inner: ParamGroebnerBasis,
    pool: Py<PyExprPool>,
    var_ids: Vec<ExprId>,
    param_ids: Vec<ExprId>,
}

#[cfg(feature = "groebner")]
impl PyParamGroebnerBasis {
    fn wrap(&self, py: Python<'_>, p: ParamGbPoly) -> PyParamGbPoly {
        PyParamGbPoly::with_ctx(py, p, Some(&self.pool), &self.var_ids, &self.param_ids)
    }

    /// Shared constructor for `ParametricGroebnerBasis.compute` and for
    /// `GroebnerBasis.compute(..., params=[...])`.
    fn build(
        py: Python<'_>,
        polys: Vec<PyRef<PyExpr>>,
        vars: Vec<PyRef<PyExpr>>,
        params: Vec<PyRef<PyExpr>>,
        order: Option<&str>,
    ) -> PyResult<PyParamGroebnerBasis> {
        if polys.is_empty() || vars.is_empty() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "a parametric Gröbner basis needs at least one polynomial and one variable",
            ));
        }
        let var_ids: Vec<ExprId> = vars.iter().map(|v| v.id).collect();
        let param_ids: Vec<ExprId> = params.iter().map(|p| p.id).collect();
        if let Some(clash) = param_ids.iter().find(|p| var_ids.contains(p)) {
            let _ = clash;
            return Err(pyo3::exceptions::PyValueError::new_err(
                "a symbol cannot be both a ring variable and a coefficient-field parameter",
            ));
        }
        let pool_py = polys[0].pool.clone_ref(py);
        let mut gens = Vec::with_capacity(polys.len());
        {
            let pool = pool_py.borrow(py);
            for p in &polys {
                // Rational in the parameters is fine — that is the coefficient
                // field.  Only a denominator in a *ring variable* is refused.
                guard_depth(&pool.inner, p.id)?;
                let pg = expr_to_param_gbpoly(p.id, &var_ids, &param_ids, &pool.inner)
                    .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
                gens.push(pg);
            }
        }
        let parsed_order = order
            .and_then(MonomialOrder::from_str)
            .unwrap_or(MonomialOrder::Lex);
        let inner =
            ParamGroebnerBasis::compute(gens, parsed_order).map_err(param_groebner_error_to_py)?;
        Ok(PyParamGroebnerBasis {
            inner,
            pool: pool_py,
            var_ids,
            param_ids,
        })
    }

    fn rational_values(&self, values: &[Bound<'_, PyAny>]) -> PyResult<Vec<Rational>> {
        let vals = values
            .iter()
            .map(py_to_rational)
            .collect::<PyResult<Vec<Rational>>>()?;
        if vals.len() != self.inner.n_params() {
            return Err(param_groebner_error_to_py(ParamGroebnerError::WrongArity {
                expected: self.inner.n_params(),
                got: vals.len(),
            }));
        }
        Ok(vals)
    }
}

#[cfg(feature = "groebner")]
#[pymethods]
impl PyParamGroebnerBasis {
    /// Compute a Gröbner basis in ``Q(params)[vars]``.
    ///
    /// Parameters
    /// ----------
    /// polys : list[Expr]
    ///     Polynomial expressions, each meaning ``p = 0``.  They must be
    ///     polynomial in *vars* and in *params*.
    /// vars : list[Expr]
    ///     The ring variables — the ones the monomial order sees.
    /// params : list[Expr]
    ///     Symbols to place in the coefficient field.  Must be disjoint from
    ///     *vars*.
    /// order : str, optional
    ///     ``"lex"`` (default), ``"grevlex"`` or ``"grlex"``.  Lex is what
    ///     elimination needs: order the variables to eliminate first.
    #[staticmethod]
    #[pyo3(signature = (polys, vars, params, order=None))]
    fn compute(
        py: Python<'_>,
        polys: Vec<PyRef<PyExpr>>,
        vars: Vec<PyRef<PyExpr>>,
        params: Vec<PyRef<PyExpr>>,
        order: Option<&str>,
    ) -> PyResult<PyParamGroebnerBasis> {
        same_pool!("ParametricGroebnerBasis.compute"; polys, vars, params);
        PyParamGroebnerBasis::build(py, polys, vars, params, order)
    }

    /// The monomial order the generators are reduced under.
    #[getter]
    fn order(&self) -> &'static str {
        self.inner.order().as_str()
    }

    /// Number of parameters in the coefficient field.
    #[getter]
    fn n_params(&self) -> usize {
        self.inner.n_params()
    }

    /// The ring variables naming exponent slots 0, 1, ….
    fn variables(&self, py: Python<'_>) -> Vec<PyExpr> {
        self.var_ids
            .iter()
            .map(|&id| PyExpr {
                id,
                pool: self.pool.clone_ref(py),
            })
            .collect()
    }

    /// The parameters of the coefficient field, in order.
    fn parameters(&self, py: Python<'_>) -> Vec<PyExpr> {
        self.param_ids
            .iter()
            .map(|&id| PyExpr {
                id,
                pool: self.pool.clone_ref(py),
            })
            .collect()
    }

    /// The polynomials in the parameters whose non-vanishing this basis
    /// assumed, as :class:`Expr`.
    ///
    /// Each is irreducible, primitive and has a positive leading coefficient.
    /// The basis is valid at exactly the parameter points where **none** of
    /// them vanishes; the degeneracy locus is the union of the hypersurfaces
    /// they cut out.  An empty list means the basis holds everywhere.
    ///
    /// The list is *sufficient, not necessary* — a point on the locus may still
    /// be fine, but this computation cannot see that, and the honest report is
    /// the hypothesis it actually used.
    ///
    /// Example::
    ///
    ///     gb = alkahest.GroebnerBasis.compute([a*x - y, x + y - one], [x, y], params=[a])
    ///     [str(c) for c in gb.conditions()]   # ['a + 1']
    fn conditions(&self, py: Python<'_>) -> PyResult<Vec<PyExpr>> {
        let pool = self.pool.borrow(py);
        let mut out = Vec::with_capacity(self.inner.conditions().len());
        for c in self.inner.conditions() {
            let id = parampoly_to_expr(c, &self.param_ids, &pool.inner).ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err(
                    "condition mentions more parameters than were named",
                )
            })?;
            out.push(PyExpr {
                id,
                pool: self.pool.clone_ref(py),
            });
        }
        Ok(out)
    }

    /// The conditions that vanish at *values* — empty exactly when the basis
    /// applies at that parameter point.
    fn vanishing_conditions(
        &self,
        py: Python<'_>,
        values: Vec<Bound<'_, PyAny>>,
    ) -> PyResult<Vec<PyExpr>> {
        let vals = self.rational_values(&values)?;
        let pool = self.pool.borrow(py);
        let mut out = Vec::new();
        for c in self.inner.vanishing_conditions(&vals) {
            let id = parampoly_to_expr(&c, &self.param_ids, &pool.inner).ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err(
                    "condition mentions more parameters than were named",
                )
            })?;
            out.push(PyExpr {
                id,
                pool: self.pool.clone_ref(py),
            });
        }
        Ok(out)
    }

    /// True when *values* lies off the degeneracy locus.
    fn is_regular_at(&self, values: Vec<Bound<'_, PyAny>>) -> PyResult<bool> {
        let vals = self.rational_values(&values)?;
        Ok(self.inner.is_regular_at(&vals))
    }

    /// Substitute rational values for the parameters, giving an ordinary
    /// :class:`GroebnerBasis` over ℚ.
    ///
    /// Off the degeneracy locus the result is exactly what
    /// :meth:`GroebnerBasis.compute` would return for the specialised system.
    /// On it, this raises `ParamGroebnerError` with ``.code ==
    /// "E-PARAMGB-004"`` rather than handing back something that is not a
    /// basis — check first with :meth:`is_regular_at` if that is a normal
    /// outcome for your caller.
    ///
    /// Parameters
    /// ----------
    /// values : list
    ///     One rational value per parameter, in :meth:`parameters` order.
    /// verify : bool, optional
    ///     When the point is on the locus, re-solve the specialised system over
    ///     ℚ and compare, instead of refusing on :meth:`conditions` alone.
    ///     :meth:`conditions` is sufficient but not necessary — most of it is
    ///     leading coefficients that were inverted inside the Buchberger loop
    ///     and then cancelled — so on small-integer parameter grids **a quarter
    ///     to a half of the refusals are unnecessary**, dominated by parameters
    ///     equal to exactly 0.  With ``verify=True`` those points return a
    ///     basis; genuinely degenerate points still raise ``E-PARAMGB-004``.
    ///     The default is ``False`` because verification costs a second Gröbner
    ///     basis over ℚ.  It changes only *completeness* — the refusals were
    ///     never unsound.
    ///
    /// Example::
    ///
    ///     gb = alkahest.GroebnerBasis.compute([a*x - y, c*x + d*y - one],
    ///                                         [x, y], params=[a, c, d])
    ///     gb.specialize([0, 1, 1])                  # E-PARAMGB-004
    ///     gb.specialize([0, 1, 1], verify=True)     # a GroebnerBasis
    #[pyo3(signature = (values, verify=false))]
    fn specialize(
        &self,
        py: Python<'_>,
        values: Vec<Bound<'_, PyAny>>,
        verify: bool,
    ) -> PyResult<PyGroebnerBasis> {
        let vals = self.rational_values(&values)?;
        let gens = if verify {
            self.inner.specialize_verified(&vals)
        } else {
            self.inner.specialize(&vals)
        }
        .map_err(param_groebner_error_to_py)?;
        Ok(PyGroebnerBasis {
            inner: GroebnerBasis::from_generators(gens, self.inner.order()),
            pool: Some(self.pool.clone_ref(py)),
            var_ids: self.var_ids.clone(),
        })
    }

    /// The elimination ideal `I ∩ Q(params)[remaining vars]`.
    ///
    /// Same contract as :meth:`GroebnerBasis.eliminate`: under a ``"lex"``
    /// basis with the eliminated variables ordered **first**, the generators
    /// free of them generate the elimination ideal.  The conditions travel with
    /// the result — eliminating does not make the hypotheses go away.
    fn eliminate(
        &self,
        py: Python<'_>,
        vars: Vec<PyRef<PyExpr>>,
    ) -> PyResult<PyParamGroebnerBasis> {
        same_pool!("ParametricGroebnerBasis.eliminate"; self.pool, vars);
        let mut indices = Vec::with_capacity(vars.len());
        for v in &vars {
            match self.var_ids.iter().position(|&id| id == v.id) {
                Some(i) => indices.push(i),
                None => {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "eliminate() was given a symbol this basis is not written over; \
                         parameters cannot be eliminated — they are in the coefficient field",
                    ))
                }
            }
        }
        Ok(PyParamGroebnerBasis {
            inner: self.inner.eliminate(&indices),
            pool: self.pool.clone_ref(py),
            var_ids: self.var_ids.clone(),
            param_ids: self.param_ids.clone(),
        })
    }

    /// The generators as :class:`ParametricGbPoly`. Equivalent to ``list(basis)``.
    fn polynomials(&self, py: Python<'_>) -> Vec<PyParamGbPoly> {
        self.inner
            .generators()
            .iter()
            .map(|p| self.wrap(py, p.clone()))
            .collect()
    }

    /// The generators as :class:`Expr`, each meaning ``g = 0``.
    fn to_exprs(&self, py: Python<'_>) -> PyResult<Vec<PyExpr>> {
        let ids: Option<Vec<ExprId>> = {
            let pool = self.pool.borrow(py);
            self.inner
                .generators()
                .iter()
                .map(|g| paramgbpoly_to_expr(g, &self.var_ids, &self.param_ids, &pool.inner))
                .collect()
        };
        match ids {
            Some(ids) => Ok(ids
                .into_iter()
                .map(|id| PyExpr {
                    id,
                    pool: self.pool.clone_ref(py),
                })
                .collect()),
            None => Err(pyo3::exceptions::PyValueError::new_err(
                "basis is over more variables or parameters than were named",
            )),
        }
    }

    /// Reduce a polynomial modulo this basis; the remainder is a
    /// :class:`ParametricGbPoly`.
    ///
    /// Accepts a :class:`ParametricGbPoly` or an :class:`Expr`.  The `Expr` may
    /// be **rational in the parameters** — a ``den**-1`` factor is an ordinary
    /// element of the coefficient field ``Q(params)``, not a non-polynomial —
    /// so this basis's own :meth:`to_exprs` output is valid input.  Only a
    /// denominator in a *ring variable* is refused.
    fn reduce(&self, py: Python<'_>, p: &Bound<'_, PyAny>) -> PyResult<PyParamGbPoly> {
        let poly = self.coerce(py, p)?;
        Ok(self.wrap(py, self.inner.reduce(&poly)))
    }

    /// Ideal membership: true exactly when :meth:`reduce` gives zero.
    ///
    /// Same input contract as :meth:`reduce`; in particular
    /// ``gb.contains(gb.to_exprs()[i])`` is true for every ``i``.
    ///
    /// Example::
    ///
    ///     gb = alkahest.GroebnerBasis.compute([a*x - one], [x], params=[a])
    ///     gb.to_exprs()                    # ['(x + (-1 * a^-1))']
    ///     gb.contains(gb.to_exprs()[0])    # True
    fn contains(&self, py: Python<'_>, p: &Bound<'_, PyAny>) -> PyResult<bool> {
        let poly = self.coerce(py, p)?;
        Ok(self.inner.contains(&poly))
    }

    /// True when every generator of *other* lies in this ideal, i.e.
    /// ``<other> ⊆ <self>`` in ``Q(params)[vars]``.
    ///
    /// Returns ``False`` when the two bases are written over different numbers
    /// of variables or parameters — there is no shared ring to compare them in.
    fn contains_ideal(&self, other: PyRef<PyParamGroebnerBasis>) -> bool {
        self.inner.contains_ideal(&other.inner)
    }

    /// True when *other* generates the **same ideal** of ``Q(params)[vars]``.
    ///
    /// This is exact, not generic: reduction over ``Q(params)`` only ever
    /// divides by non-zero field elements, so neither basis's
    /// :meth:`conditions` enters the answer.  Those conditions still bound what
    /// each basis says about a *specialised* parameter point — equal ideals
    /// over the fraction field can specialise differently on the locus.
    ///
    /// Example::
    ///
    ///     g1 = alkahest.GroebnerBasis.compute([a*x - one], [x], params=[a])
    ///     g2 = alkahest.GroebnerBasis.compute([a*a*x - a], [x], params=[a])
    ///     g1.equals_ideal(g2)              # True
    fn equals_ideal(&self, other: PyRef<PyParamGroebnerBasis>) -> bool {
        self.inner.equals_ideal(&other.inner)
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    /// Generator `i`; negative indices count from the end.
    fn __getitem__(&self, py: Python<'_>, index: isize) -> PyResult<PyParamGbPoly> {
        let n = self.inner.len() as isize;
        let i = if index < 0 { index + n } else { index };
        if i < 0 || i >= n {
            return Err(pyo3::exceptions::PyIndexError::new_err(
                "ParametricGroebnerBasis index out of range",
            ));
        }
        Ok(self.wrap(py, self.inner.generators()[i as usize].clone()))
    }

    /// Iterate over the generators.
    fn __iter__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let list = pyo3::types::PyList::empty(py);
        for p in self.inner.generators() {
            list.append(Py::new(py, self.wrap(py, p.clone()))?)?;
        }
        list.as_any().try_iter()?.into_py_any(py)
    }

    fn __repr__(&self) -> String {
        format!(
            "ParametricGroebnerBasis(n_generators={}, n_params={}, n_conditions={})",
            self.inner.len(),
            self.inner.n_params(),
            self.inner.conditions().len()
        )
    }
}

#[cfg(feature = "groebner")]
impl PyParamGroebnerBasis {
    /// Accept a `ParametricGbPoly` as-is, or convert an `Expr` against this
    /// basis's variable and parameter lists.
    fn coerce(&self, py: Python<'_>, p: &Bound<'_, PyAny>) -> PyResult<ParamGbPoly> {
        if let Ok(pg) = p.cast::<PyParamGbPoly>() {
            return Ok(pg.borrow().inner.clone());
        }
        if let Ok(expr) = p.cast::<PyExpr>() {
            same_pool!("ParametricGroebnerBasis"; self.pool, expr.borrow());
            let pool = self.pool.borrow(py);
            // Over `Q(params)` a `den**-1` factor in the parameters is an
            // ordinary coefficient, not a non-polynomial — so this accepts the
            // basis's own `to_exprs()` output, which always carries them.
            guard_depth(&pool.inner, expr.borrow().id)?;
            return expr_to_param_gbpoly(
                expr.borrow().id,
                &self.var_ids,
                &self.param_ids,
                &pool.inner,
            )
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()));
        }
        Err(pyo3::exceptions::PyTypeError::new_err(
            "expected a ParametricGbPoly or an Expr",
        ))
    }
}

#[cfg(feature = "groebner")]
fn py_monomial_order_for_dae(order: Option<&str>) -> MonomialOrder {
    order
        .and_then(MonomialOrder::from_str)
        .unwrap_or(MonomialOrder::GRevLex)
}

/// V2-13 — result of Rosenfeld–Gröbner-style differential elimination.
///
/// Returned by :func:`rosenfeld_groebner`.  The eliminated relations are in
/// :meth:`final_basis`; read them with ``result.final_basis().to_exprs()``.
///
/// Attributes
/// ----------
/// consistent : bool
///     ``False`` iff the unit ideal was reached — the system has no common
///     jet solution over ℚ, i.e. the equations are contradictory.
/// truncated : bool
///     ``True`` if prolongation stopped at ``max_prolong_rounds`` rather than
///     because the differential chain saturated.  A truncated basis is a
///     *sound* set of consequences of the system but need not be complete, so
///     "not in the basis" does not mean "not a consequence".
/// prolongation_rounds : int
///     Number of prolongation rounds that contributed new relations.
#[cfg(feature = "groebner")]
#[pyclass(name = "RosenfeldGroebnerResult")]
struct PyRosenfeldGroebnerResult {
    #[pyo3(get)]
    consistent: bool,
    #[pyo3(get)]
    truncated: bool,
    #[pyo3(get)]
    prolongation_rounds: usize,
    working_dae: DAE,
    final_basis: Option<GroebnerBasis>,
    pool: Py<PyExprPool>,
    /// Jet variables indexing the exponent vectors of `final_basis`.
    var_ids: Vec<ExprId>,
}

#[cfg(feature = "groebner")]
#[pymethods]
impl PyRosenfeldGroebnerResult {
    /// The prolonged :class:`DAE`: the input system plus the derivative jets
    /// introduced while differentiating it.
    fn working_dae(&self, py: Python<'_>) -> PyDAE {
        PyDAE {
            inner: self.working_dae.clone(),
            pool: self.pool.clone_ref(py),
        }
    }

    /// The jet variables indexing the basis, in exponent-slot order.
    ///
    /// These are the symbols the elimination actually ran over — the time
    /// variable, the declared states and derivatives, and every higher jet
    /// (``d2x/dt2``, …) introduced by prolongation.
    fn variables(&self, py: Python<'_>) -> Vec<PyExpr> {
        self.var_ids
            .iter()
            .map(|&id| PyExpr {
                id,
                pool: self.pool.clone_ref(py),
            })
            .collect()
    }

    /// The saturated Gröbner basis, or ``None`` when the system is
    /// inconsistent.
    ///
    /// The returned :class:`GroebnerBasis` knows its variable ordering, so
    /// ``final_basis().to_exprs()`` gives the eliminated relations as
    /// :class:`Expr`.
    ///
    /// Example::
    ///
    ///     r = alkahest.rosenfeld_groebner(dae, max_prolong_rounds=1)
    ///     for eq in r.final_basis().to_exprs():
    ///         print(eq, "= 0")
    fn final_basis(&self, py: Python<'_>) -> PyResult<Option<Py<PyGroebnerBasis>>> {
        match &self.final_basis {
            None => Ok(None),
            Some(gb) => Ok(Some(Py::new(
                py,
                PyGroebnerBasis {
                    inner: gb.clone(),
                    pool: Some(self.pool.clone_ref(py)),
                    var_ids: self.var_ids.clone(),
                },
            )?)),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "RosenfeldGroebnerResult(consistent={}, truncated={})",
            self.consistent, self.truncated
        )
    }
}

#[cfg(feature = "groebner")]
#[pyclass(name = "DaeIndexReduction")]
struct PyDaeIndexReduction {
    inner: DaeIndexReduction,
    pool: Py<PyExprPool>,
    /// Jet variables for the Gröbner fallback; empty when Pantelides won.
    var_ids: Vec<ExprId>,
}

#[cfg(feature = "groebner")]
#[pymethods]
impl PyDaeIndexReduction {
    #[getter]
    fn used_pantelides(&self) -> bool {
        matches!(self.inner, DaeIndexReduction::Pantelides(_))
    }

    #[getter]
    fn used_rosenfeld_groebner(&self) -> bool {
        matches!(self.inner, DaeIndexReduction::Rosenfeld(_))
    }

    /// Pantelides-reduced DAE if Pantelides succeeded; else Rosenfeld working DAE.
    fn dae(&self, py: Python<'_>) -> PyDAE {
        let dae = match &self.inner {
            DaeIndexReduction::Pantelides(p) => p.reduced_dae.clone(),
            DaeIndexReduction::Rosenfeld(r) => r.working_dae.clone(),
        };
        PyDAE {
            inner: dae,
            pool: self.pool.clone_ref(py),
        }
    }

    fn rosenfeld_groebner_result(&self, py: Python<'_>) -> Option<Py<PyRosenfeldGroebnerResult>> {
        match &self.inner {
            DaeIndexReduction::Rosenfeld(r) => Py::new(
                py,
                PyRosenfeldGroebnerResult {
                    consistent: r.consistent,
                    truncated: r.truncated,
                    prolongation_rounds: r.prolongation_rounds,
                    working_dae: r.working_dae.clone(),
                    final_basis: r.final_basis.clone(),
                    pool: self.pool.clone_ref(py),
                    var_ids: self.var_ids.clone(),
                },
            )
            .ok(),
            _ => None,
        }
    }

    fn __repr__(&self) -> String {
        match &self.inner {
            DaeIndexReduction::Pantelides(p) => format!(
                "DaeIndexReduction(pantelides, differentiation_steps={})",
                p.differentiation_steps
            ),
            DaeIndexReduction::Rosenfeld(_) => "DaeIndexReduction(rosenfeld_groebner)".to_string(),
        }
    }
}

/// M9 × V2-13 — result of a **parametric** differential elimination.
///
/// Returned by :func:`rosenfeld_groebner` when ``params`` is given.  Same shape
/// as :class:`RosenfeldGroebnerResult`, except that :meth:`final_basis` is a
/// :class:`ParametricGroebnerBasis` over ``Q(params)`` — so it carries
/// :meth:`~ParametricGroebnerBasis.conditions` and
/// :meth:`~ParametricGroebnerBasis.specialize`, and the parameters never enter
/// the monomial order.
///
/// Attributes
/// ----------
/// consistent : bool
///     ``False`` iff the unit ideal was reached over ``Q(params)``.
/// truncated : bool
///     ``True`` if prolongation stopped on the budget or on ``minimal=True``
///     rather than because differentiating stopped adding relations.  A
///     truncated basis is a *sound* set of consequences of the system but need
///     not be complete.
/// prolongation_rounds : int
///     Number of prolongation rounds that contributed new relations.
/// minimal_prolongation_rounds : int or None
///     The lowest round count at which the elimination ideal with respect to
///     ``eliminate`` was non-empty; ``None`` when no round was informative or
///     no ``eliminate`` list was given.  **Scope:** this is "the first round
///     that leaves a generator after elimination", not a theorem — for
///     multi-output models the criterion is known to be wrong, because one
///     output can become informative several rounds before the others.  Treat
///     it as a cost signal, not a certificate.
#[cfg(feature = "groebner")]
#[pyclass(name = "ParametricRosenfeldGroebnerResult")]
struct PyParametricRosenfeldResult {
    #[pyo3(get)]
    consistent: bool,
    #[pyo3(get)]
    truncated: bool,
    #[pyo3(get)]
    prolongation_rounds: usize,
    #[pyo3(get)]
    minimal_prolongation_rounds: Option<usize>,
    working_dae: DAE,
    final_basis: Option<ParamGroebnerBasis>,
    pool: Py<PyExprPool>,
    var_ids: Vec<ExprId>,
    param_ids: Vec<ExprId>,
}

#[cfg(feature = "groebner")]
#[pymethods]
impl PyParametricRosenfeldResult {
    /// The prolonged :class:`DAE`: the input system plus every derivative jet
    /// introduced while differentiating it.
    fn working_dae(&self, py: Python<'_>) -> PyDAE {
        PyDAE {
            inner: self.working_dae.clone(),
            pool: self.pool.clone_ref(py),
        }
    }

    /// The jet variables indexing the basis, in exponent-slot order.
    ///
    /// The parameters are **not** here — they are in the coefficient field.
    fn variables(&self, py: Python<'_>) -> Vec<PyExpr> {
        self.var_ids
            .iter()
            .map(|&id| PyExpr {
                id,
                pool: self.pool.clone_ref(py),
            })
            .collect()
    }

    /// The parameters of the coefficient field, in order.
    fn parameters(&self, py: Python<'_>) -> Vec<PyExpr> {
        self.param_ids
            .iter()
            .map(|&id| PyExpr {
                id,
                pool: self.pool.clone_ref(py),
            })
            .collect()
    }

    /// The saturated :class:`ParametricGroebnerBasis`, or ``None`` when the
    /// system is inconsistent.
    ///
    /// Example::
    ///
    ///     r = alkahest.rosenfeld_groebner(dae, params=[a], eliminate=[x])
    ///     io = r.final_basis().eliminate([x, dx])
    ///     [str(e) for e in io.to_exprs()]
    fn final_basis(&self, py: Python<'_>) -> PyResult<Option<Py<PyParamGroebnerBasis>>> {
        match &self.final_basis {
            None => Ok(None),
            Some(gb) => Ok(Some(Py::new(
                py,
                PyParamGroebnerBasis {
                    inner: gb.clone(),
                    pool: self.pool.clone_ref(py),
                    var_ids: self.var_ids.clone(),
                    param_ids: self.param_ids.clone(),
                },
            )?)),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "ParametricRosenfeldGroebnerResult(consistent={}, truncated={}, \
             prolongation_rounds={}, minimal_prolongation_rounds={:?})",
            self.consistent,
            self.truncated,
            self.prolongation_rounds,
            self.minimal_prolongation_rounds
        )
    }
}

/// `alkahest.rosenfeld_groebner(dae, order=None, max_prolong_rounds=None)` —
/// Rosenfeld–Gröbner-style differential elimination.
///
/// Prolongs the system (differentiates each equation, introducing higher jets
/// as new indeterminates) and computes a Gröbner basis after each round, until
/// differentiating adds nothing new to the ideal or the round budget runs out.
/// The basis is the set of *algebraic consequences* of the differential
/// system — the input–output relations elimination is after.
///
/// Parameters
/// ----------
/// dae : DAE
///     The system, polynomial in its variables and derivative symbols.
/// order : str, optional
///     Monomial order — ``"grevlex"`` (default), ``"grlex"`` or ``"lex"``.
///     Use ``"lex"`` when you want elimination-ordered generators.
/// max_prolong_rounds : int, optional
///     Prolongation budget (default 8).  Nonlinear jets often do not saturate
///     in finitely many algebraic steps, so hitting the budget is normal and
///     sets :attr:`RosenfeldGroebnerResult.truncated`.
/// params : list[Expr], optional
///     Symbols to put in the **coefficient field** ``Q(params)`` rather than in
///     the ring (M9).  Without this every free symbol is a ring variable, so a
///     model parameter enlarges the monomial order, the pair schedule and the
///     staircase — which is the difference between eliminating states from
///     ``Q[states, jets, params]`` and from ``Q(params)[states, jets]``.  With
///     ``params`` the return type is
///     :class:`ParametricRosenfeldGroebnerResult` and the basis is
///     :class:`ParametricGroebnerBasis`; without it nothing changes.
///
///     The parameters must not be DAE variables, derivatives or the time
///     variable.
/// eliminate : list[Expr], optional
///     Variables the caller intends to eliminate — typically the unobserved
///     states.  Their whole jet chain goes with them: naming ``x`` also names
///     ``dx/dt``, ``d2x/dt2``, … as prolongation introduces them.  Supplying
///     this makes :attr:`ParametricRosenfeldGroebnerResult.minimal_prolongation_rounds`
///     available and enables the over-prolongation warning.  Requires
///     ``params``.
/// minimal : bool, optional
///     Stop at the first prolongation round whose elimination ideal with
///     respect to ``eliminate`` is non-empty, instead of prolonging to the
///     budget.  One prolongation too many is expensive out of all proportion —
///     on SIR it is 0.002 s and one 4-term relation against 20.9 s and thirteen
///     generators of up to 233 terms — and the over-supplied result is correct,
///     so nothing else signals it.  Requires ``eliminate``.
///
///     Not a minimality guarantee: see
///     :attr:`ParametricRosenfeldGroebnerResult.minimal_prolongation_rounds`
///     for the scope, in particular for multi-output models.
///
/// Returns
/// -------
/// RosenfeldGroebnerResult or ParametricRosenfeldGroebnerResult
///     Read the relations with ``result.final_basis().to_exprs()``.
///
/// Warns
/// -----
/// UserWarning
///     When ``eliminate`` is given, the elimination ideal was already non-empty
///     at an earlier round, and ``minimal`` was not set.
///
/// Example::
///
///     t, x, dx = p.symbol("t"), p.symbol("x"), p.symbol("dx/dt")
///     dae = alkahest.DAE.new([dx - x], [x], [dx], t)
///     r = alkahest.rosenfeld_groebner(dae, max_prolong_rounds=1)
///     r.consistent                      # True
///     r.final_basis().to_exprs()        # the eliminated relations, as Expr
///
///     # a is a coefficient, not a fourth ring variable
///     dae = alkahest.DAE.new([dx - a*x], [x], [dx], t)
///     r = alkahest.rosenfeld_groebner(dae, params=[a], max_prolong_rounds=1)
///     r.final_basis().conditions()
#[cfg(feature = "groebner")]
#[pyfunction]
#[pyo3(
    name = "rosenfeld_groebner",
    signature = (dae, order=None, max_prolong_rounds=None, params=None, eliminate=None, minimal=false)
)]
fn py_rosenfeld_groebner(
    py: Python<'_>,
    dae: PyRef<PyDAE>,
    order: Option<&str>,
    max_prolong_rounds: Option<usize>,
    params: Option<Vec<PyRef<PyExpr>>>,
    eliminate: Option<Vec<PyRef<PyExpr>>>,
    minimal: bool,
) -> PyResult<Py<PyAny>> {
    same_pool!("rosenfeld_groebner"; dae, params, eliminate);
    let param_ids: Vec<ExprId> = params
        .as_ref()
        .map(|ps| ps.iter().map(|p| p.id).collect())
        .unwrap_or_default();
    let eliminate_ids: Vec<ExprId> = eliminate
        .as_ref()
        .map(|es| es.iter().map(|e| e.id).collect())
        .unwrap_or_default();

    if param_ids.is_empty() {
        if !eliminate_ids.is_empty() || minimal {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "eliminate= and minimal= are only available on the parametric path; \
                 pass params=[...] as well",
            ));
        }
        return catch_internal_panic("rosenfeld_groebner", || {
            py_rosenfeld_groebner_plain(py, dae, order, max_prolong_rounds)
        });
    }
    if minimal && eliminate_ids.is_empty() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "minimal=True needs eliminate=[...]: there is no notion of an informative \
             prolongation round without knowing which variables are being eliminated",
        ));
    }

    let pool_py = dae.pool.clone_ref(py);
    let requested_rounds = max_prolong_rounds.unwrap_or(8);
    let out = catch_internal_panic("rosenfeld_groebner", || {
        let pool = pool_py.borrow(py);
        Ok(rosenfeld_groebner_parametric(
            &dae.inner,
            &pool.inner,
            &param_ids,
            ParametricProlongOpts {
                order: py_monomial_order_for_dae(order),
                max_prolong_rounds: requested_rounds,
                eliminate: &eliminate_ids,
                minimal,
            },
        ))
    })?;
    let (r, ranking) = out.map_err(diffalg_error_to_py)?;

    // The blow-up from one prolongation too many is silent otherwise: the
    // answer is correct, just enormously more expensive.
    if !minimal {
        if let Some(m) = r.minimal_prolongation_rounds {
            if m < r.prolongation_rounds {
                let msg = format!(
                    "rosenfeld_groebner prolonged {} rounds, but the elimination ideal was \
                     already non-empty after {m}; the extra rounds are correct but can cost \
                     orders of magnitude. Pass minimal=True to stop at the first informative \
                     round (see minimal_prolongation_rounds for its scope).",
                    r.prolongation_rounds
                );
                pyo3::PyErr::warn(
                    py,
                    &py.get_type::<pyo3::exceptions::PyUserWarning>(),
                    &std::ffi::CString::new(msg)?,
                    1,
                )?;
            }
        }
    }

    Py::new(
        py,
        PyParametricRosenfeldResult {
            consistent: r.consistent,
            truncated: r.truncated,
            prolongation_rounds: r.prolongation_rounds,
            minimal_prolongation_rounds: r.minimal_prolongation_rounds,
            working_dae: r.working_dae,
            final_basis: r.final_basis,
            pool: pool_py,
            var_ids: ranking.vars,
            param_ids,
        },
    )?
    .into_py_any(py)
}

/// A Rosenfeld–Gröbner error as Python sees it: `BudgetExceededError` when the
/// active budget stopped the elimination (the trip travels out of band, see
/// `diffalg::budget_guarded`), otherwise the `ValueError` it always was.
#[cfg(feature = "groebner")]
fn diffalg_error_to_py(e: alkahest_core::diffalg::DiffAlgError) -> PyErr {
    if matches!(e, alkahest_core::diffalg::DiffAlgError::NotPolynomial(_)) {
        if let Some(err) = Python::attach(budget_trip_to_py) {
            return err;
        }
    }
    pyo3::exceptions::PyValueError::new_err(e.to_string())
}

#[cfg(feature = "groebner")]
fn py_rosenfeld_groebner_plain(
    py: Python<'_>,
    dae: PyRef<PyDAE>,
    order: Option<&str>,
    max_prolong_rounds: Option<usize>,
) -> PyResult<Py<PyAny>> {
    let pool_py = dae.pool.clone_ref(py);
    let r = {
        let pool = pool_py.borrow(py);
        rosenfeld_groebner_ranked(
            &dae.inner,
            &pool.inner,
            py_monomial_order_for_dae(order),
            max_prolong_rounds.unwrap_or(8),
        )
    };
    let (r, ranking) = r.map_err(diffalg_error_to_py)?;
    Py::new(
        py,
        PyRosenfeldGroebnerResult {
            consistent: r.consistent,
            truncated: r.truncated,
            prolongation_rounds: r.prolongation_rounds,
            working_dae: r.working_dae,
            final_basis: r.final_basis,
            pool: pool_py,
            var_ids: ranking.vars,
        },
    )?
    .into_py_any(py)
}

#[cfg(feature = "groebner")]
#[pyfunction]
#[pyo3(name = "dae_index_reduce", signature = (dae, order=None))]
fn py_dae_index_reduce(
    py: Python<'_>,
    dae: PyRef<PyDAE>,
    order: Option<&str>,
) -> PyResult<PyDaeIndexReduction> {
    let pool_py = dae.pool.clone_ref(py);
    let out = catch_internal_panic("dae_index_reduce", || {
        let pool = pool_py.borrow(py);
        Ok(dae_index_reduce_ranked(
            &dae.inner,
            &pool.inner,
            py_monomial_order_for_dae(order),
        ))
    })?;
    let (inner, ranking) =
        out.map_err(|e| dae_error_to_py(alkahest_core::DaeStructureError::Dae(e)))?;
    Ok(PyDaeIndexReduction {
        inner,
        pool: pool_py,
        var_ids: ranking.map(|r| r.vars).unwrap_or_default(),
    })
}

#[cfg(feature = "groebner")]
#[pyclass(name = "PrimaryComponent")]
struct PyPrimaryComponent {
    primary: GroebnerBasis,
    associated_prime: GroebnerBasis,
    pool: Py<PyExprPool>,
    var_ids: Vec<ExprId>,
}

#[cfg(feature = "groebner")]
#[pymethods]
impl PyPrimaryComponent {
    /// Gröbner basis of the primary component.
    #[pyo3(name = "primary")]
    fn py_primary(&self, py: Python<'_>) -> PyResult<Py<PyGroebnerBasis>> {
        Py::new(
            py,
            PyGroebnerBasis {
                inner: self.primary.clone(),
                pool: Some(self.pool.clone_ref(py)),
                var_ids: self.var_ids.clone(),
            },
        )
    }

    /// Gröbner basis of the associated prime (√Q).
    #[pyo3(name = "associated_prime")]
    fn py_associated_prime(&self, py: Python<'_>) -> PyResult<Py<PyGroebnerBasis>> {
        Py::new(
            py,
            PyGroebnerBasis {
                inner: self.associated_prime.clone(),
                pool: Some(self.pool.clone_ref(py)),
                var_ids: self.var_ids.clone(),
            },
        )
    }

    fn __repr__(&self) -> String {
        format!(
            "PrimaryComponent(primary_generators={}, associated_generators={})",
            self.primary.len(),
            self.associated_prime.len()
        )
    }
}

#[cfg(feature = "groebner")]
#[pyfunction]
#[pyo3(name = "primary_decomposition", signature = (polys, vars))]
fn py_primary_decomposition(
    py: Python<'_>,
    polys: Vec<PyRef<PyExpr>>,
    vars: Vec<PyRef<PyExpr>>,
) -> PyResult<Vec<Py<PyPrimaryComponent>>> {
    same_pool!("primary_decomposition"; polys, vars);
    if polys.is_empty() || vars.is_empty() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "primary_decomposition requires at least one polynomial and one variable",
        ));
    }
    let pool_py = polys[0].pool.clone_ref(py);
    let pool = pool_py.borrow(py);
    let var_ids: Vec<ExprId> = vars.iter().map(|v| v.id).collect();
    let mut gb_polys = Vec::with_capacity(polys.len());
    for p in &polys {
        guard_depth(&pool.inner, p.id)?;
        let gbp = expr_to_gbpoly(p.id, &var_ids, &pool.inner)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        gb_polys.push(gbp);
    }
    drop(pool);
    let (comps, side) = core_call(|| primary_decomposition(gb_polys, MonomialOrder::Lex));
    let comps = comps.map_err(|e| ideal_error_to_py(e, side))?;
    let mut out = Vec::with_capacity(comps.len());
    for c in comps {
        out.push(Py::new(
            py,
            PyPrimaryComponent {
                primary: c.primary,
                associated_prime: c.associated_prime,
                pool: pool_py.clone_ref(py),
                var_ids: var_ids.clone(),
            },
        )?);
    }
    Ok(out)
}

/// Radical √I of the ideal generated by `polys`.
///
/// If *vars* is omitted, free symbols across all *polys* are used (sorted by
/// internal id). At least one free symbol must be present.
#[cfg(feature = "groebner")]
#[pyfunction]
#[pyo3(name = "radical", signature = (polys, vars=None))]
fn py_ideal_radical(
    py: Python<'_>,
    polys: Vec<PyRef<PyExpr>>,
    vars: Option<Vec<PyRef<PyExpr>>>,
) -> PyResult<Py<PyGroebnerBasis>> {
    same_pool!("radical"; polys, vars);
    if polys.is_empty() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "radical requires at least one polynomial",
        ));
    }
    let pool_py = polys[0].pool.clone_ref(py);
    let pool = pool_py.borrow(py);
    let var_ids: Vec<ExprId> = match vars {
        Some(v) => {
            if v.is_empty() {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "radical requires at least one variable",
                ));
            }
            v.iter().map(|v| v.id).collect()
        }
        None => {
            let mut set = std::collections::BTreeSet::new();
            for p in &polys {
                guard_depth(&pool.inner, p.id)?;
                for v in alkahest_core::collect_free_vars(p.id, &pool.inner) {
                    set.insert(v);
                }
            }
            let ids: Vec<ExprId> = set.into_iter().collect();
            if ids.is_empty() {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "radical: no free symbols found to use as variables",
                ));
            }
            ids
        }
    };
    let mut gb_polys = Vec::with_capacity(polys.len());
    for p in &polys {
        guard_depth(&pool.inner, p.id)?;
        let gbp = expr_to_gbpoly(p.id, &var_ids, &pool.inner)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        gb_polys.push(gbp);
    }
    drop(pool);
    let (gb, side) = core_call(|| core_ideal_radical(gb_polys, MonomialOrder::Lex));
    let gb = gb.map_err(|e| ideal_error_to_py(e, side))?;
    Py::new(
        py,
        PyGroebnerBasis {
            inner: gb,
            pool: Some(pool_py),
            var_ids,
        },
    )
}

// ---------------------------------------------------------------------------
// V1-4 — Polynomial system solver
// ---------------------------------------------------------------------------

#[cfg(feature = "groebner")]
use alkahest_core::{
    diophantine as core_diophantine, solve_numerical, solve_polynomial_system,
    solve_transcendental, triangularize, CertifiedPoint, DiophantineError,
    DiophantineSolution as CoreDiophantineSolution, HomotopyError, HomotopyOpts, RegularChain,
    SolutionSet, TranscendentalOutcome,
};

#[cfg(feature = "groebner")]
fn homotopy_err_to_py(e: HomotopyError) -> PyErr {
    // A budget stop is carried as `TrackerFailed` with the trip recorded out of
    // band (see `solve_numerical`'s "Budget" section).
    if matches!(e, HomotopyError::TrackerFailed(_)) {
        if let Some(err) = Python::attach(budget_trip_to_py) {
            return err;
        }
    }
    Python::attach(|py| match &e {
        HomotopyError::Algebraic(se) => {
            let exc = py.get_type::<PySolverError>();
            make_structured_err(py, &exc, se)
        }
        _ => {
            let exc = py.get_type::<PyHomotopyError>();
            make_structured_err(py, &exc, &e)
        }
    })
}

/// One homotopy endpoint with optional Smale diagnostics.
#[cfg(feature = "groebner")]
#[pyclass(name = "CertifiedSolution")]
struct PyCertifiedSolution {
    inner: CertifiedPoint,
    var_ids: Vec<ExprId>,
    pool: Py<PyExprPool>,
}

#[cfg(feature = "groebner")]
#[pymethods]
impl PyCertifiedSolution {
    #[getter]
    fn coordinates(&self) -> Vec<f64> {
        self.inner.coordinates.clone()
    }

    #[getter]
    fn max_residual(&self) -> f64 {
        self.inner.max_residual_f64
    }

    #[getter]
    fn smale_alpha(&self) -> Option<f64> {
        self.inner.smale_alpha
    }

    #[getter]
    fn smale_certified(&self) -> bool {
        self.inner.smale_certified
    }

    /// Map each variable ``Expr`` to its coordinate ``float`` (same ``vars`` order as ``solve``).
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let d = pyo3::types::PyDict::new(py);
        for (i, &c) in self.inner.coordinates.iter().enumerate() {
            let vx = PyExpr {
                id: self.var_ids[i],
                pool: self.pool.clone_ref(py),
            };
            d.set_item(vx.into_py_any(py)?, c)?;
        }
        Ok(d.into())
    }

    fn enclosures(&self) -> Vec<PyArbBall> {
        self.inner
            .enclosure
            .iter()
            .map(|b| PyArbBall { inner: b.clone() })
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "CertifiedSolution(residual={:?}, certified={})",
            self.inner.max_residual_f64, self.inner.smale_certified,
        )
    }
}

/// Result of [`diophantine`](py_diophantine): a parametric linear family,
/// a finite list of integer points, or a Pell-type description.
#[cfg(feature = "groebner")]
#[pyclass(name = "DiophantineSolution")]
struct PyDiophantineSolution {
    #[pyo3(get)]
    kind: String,
    #[pyo3(get)]
    parameter: Option<Py<PyExpr>>,
    /// ``x(t), y(t), …`` when ``kind == "parametric_linear"``.
    #[pyo3(get)]
    parametric: Option<Vec<Py<PyExpr>>>,
    /// List of coordinate tuples when ``kind == "finite"``.
    #[pyo3(get)]
    points: Option<Vec<Vec<Py<PyExpr>>>>,
    /// Coefficient ``D`` in ``x² - D·y² = 1`` or ``x² - D·y² = N``.
    #[pyo3(get)]
    pell_d: Option<Py<PyExpr>>,
    /// Fundamental unit ``(x0, y0)`` when ``kind == "pell_fundamental"``.
    #[pyo3(get)]
    fundamental: Option<(Py<PyExpr>, Py<PyExpr>)>,
    /// Right-hand ``N`` in ``x² - D·y² = N`` when ``kind == "pell_generalized"``.
    #[pyo3(get)]
    pell_n: Option<Py<PyExpr>>,
    /// A particular solution ``(x0, y0)`` when ``kind == "pell_generalized"``.
    #[pyo3(get)]
    pell_particular: Option<(Py<PyExpr>, Py<PyExpr>)>,
    /// Unit ``(ux, uy)`` with ``ux² - D·uy² = 1`` when ``kind == "pell_generalized"``.
    #[pyo3(get)]
    pell_unit: Option<(Py<PyExpr>, Py<PyExpr>)>,
}

#[cfg(feature = "groebner")]
#[pymethods]
impl PyDiophantineSolution {
    fn __repr__(&self) -> String {
        format!("DiophantineSolution(kind={:?})", self.kind)
    }
}

#[cfg(feature = "groebner")]
fn diophantine_core_to_py(
    py: Python<'_>,
    sol: CoreDiophantineSolution,
    pool_py: Py<PyExprPool>,
) -> PyResult<PyDiophantineSolution> {
    let wrap = |id: ExprId| {
        Py::new(
            py,
            PyExpr {
                id,
                pool: pool_py.clone_ref(py),
            },
        )
    };
    match sol {
        CoreDiophantineSolution::ParametricLinear { parameter, values } => {
            let mut parametric = Vec::with_capacity(values.len());
            for id in values {
                parametric.push(wrap(id)?);
            }
            Ok(PyDiophantineSolution {
                kind: "parametric_linear".into(),
                parameter: Some(wrap(parameter)?),
                parametric: Some(parametric),
                points: None,
                pell_d: None,
                fundamental: None,
                pell_n: None,
                pell_particular: None,
                pell_unit: None,
            })
        }
        CoreDiophantineSolution::Finite(rows) => {
            let mut pts = Vec::with_capacity(rows.len());
            for row in rows {
                let mut pyrow = Vec::with_capacity(row.len());
                for id in row {
                    pyrow.push(wrap(id)?);
                }
                pts.push(pyrow);
            }
            Ok(PyDiophantineSolution {
                kind: "finite".into(),
                parameter: None,
                parametric: None,
                points: Some(pts),
                pell_d: None,
                fundamental: None,
                pell_n: None,
                pell_particular: None,
                pell_unit: None,
            })
        }
        CoreDiophantineSolution::PellFundamental { d, x0, y0 } => Ok(PyDiophantineSolution {
            kind: "pell_fundamental".into(),
            parameter: None,
            parametric: None,
            points: None,
            pell_d: Some(wrap(d)?),
            fundamental: Some((wrap(x0)?, wrap(y0)?)),
            pell_n: None,
            pell_particular: None,
            pell_unit: None,
        }),
        CoreDiophantineSolution::PellGeneralized {
            d,
            n,
            x0,
            y0,
            unit_x,
            unit_y,
        } => Ok(PyDiophantineSolution {
            kind: "pell_generalized".into(),
            parameter: None,
            parametric: None,
            points: None,
            pell_d: Some(wrap(d)?),
            fundamental: None,
            pell_n: Some(wrap(n)?),
            pell_particular: Some((wrap(x0)?, wrap(y0)?)),
            pell_unit: Some((wrap(unit_x)?, wrap(unit_y)?)),
        }),
        CoreDiophantineSolution::NoSolution => Ok(PyDiophantineSolution {
            kind: "no_solution".into(),
            parameter: None,
            parametric: None,
            points: None,
            pell_d: None,
            fundamental: None,
            pell_n: None,
            pell_particular: None,
            pell_unit: None,
        }),
    }
}

/// `alkahest.diophantine(equation, vars)` — integer solutions of a binary
/// Diophantine equation.
///
/// Solves `equation = 0` over the integers in exactly two unknowns.
/// Supported patterns:
///
/// * **Linear** — returns a parametric family ``x(t), y(t)``
///   (``kind == "parametric_linear"``).
/// * **Sum of two squares** — ``x² + y² = n`` (finite list of points).
/// * **Pell / generalized Pell** — ``x² − D·y² = 1`` or ``= N``.
///
/// Raises ``DiophantineError`` when the equation is not a polynomial in
/// *vars*, has non-integer coefficients, is an unsupported pattern, or has
/// no integer solution.
///
/// Example::
///
///     sol = diophantine(x + 2*y - 5, [x, y])
///     # sol.kind == "parametric_linear"; sol.parametric = [x(t), y(t)]
#[cfg(feature = "groebner")]
#[pyfunction]
#[pyo3(name = "diophantine", signature = (equation, vars))]
fn py_diophantine(
    py: Python<'_>,
    equation: PyRef<PyExpr>,
    vars: Vec<PyRef<PyExpr>>,
) -> PyResult<PyDiophantineSolution> {
    same_pool!("diophantine"; equation, vars);
    if vars.len() != 2 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "diophantine requires exactly two Expr variables",
        ));
    }
    let pool_py = equation.pool.clone_ref(py);
    let var_ids: Vec<ExprId> = vars.iter().map(|v| v.id).collect();
    let (sol, side) = {
        let pool = pool_py.borrow(py);
        guard_depth(&pool.inner, equation.id)?;
        core_call(|| core_diophantine(&pool.inner, equation.id, &var_ids))
    };
    let sol = sol.map_err(|e| diophantine_error_to_py(e, side))?;
    diophantine_core_to_py(py, sol, pool_py)
}

#[cfg(feature = "groebner")]
#[pyfunction]
#[pyo3(name = "solve_numerical", signature = (
    equations,
    vars,
    *,
    max_bezout_paths=None,
    certify_prec_bits=None,
))]
fn py_solve_numerical(
    py: Python<'_>,
    equations: Vec<PyRef<PyExpr>>,
    vars: Vec<PyRef<PyExpr>>,
    max_bezout_paths: Option<usize>,
    certify_prec_bits: Option<u32>,
) -> PyResult<Vec<PyCertifiedSolution>> {
    same_pool!("solve_numerical"; equations, vars);
    if equations.is_empty() || vars.is_empty() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "solve_numerical requires at least one equation and one variable",
        ));
    }
    let pool_py = equations[0].pool.clone_ref(py);
    let eq_ids: Vec<ExprId> = equations.iter().map(|e| e.id).collect();
    let var_ids: Vec<ExprId> = vars.iter().map(|v| v.id).collect();
    let mut opts = HomotopyOpts::default();
    if let Some(m) = max_bezout_paths {
        opts.max_bezout_paths = m;
    }
    if let Some(b) = certify_prec_bits {
        opts.certify_prec_bits = b;
    }
    let pts = {
        let pool = pool_py.borrow(py);
        guard_depth_all(&pool.inner, &eq_ids)?;
        solve_numerical(&eq_ids, &var_ids, &pool.inner, &opts)
    };
    match pts {
        Err(e) => Err(homotopy_err_to_py(e)),
        Ok(v) => Ok(v
            .into_iter()
            .map(|inner| PyCertifiedSolution {
                inner,
                var_ids: var_ids.clone(),
                pool: pool_py.clone_ref(py),
            })
            .collect()),
    }
}

/// `alkahest.solve(equations, vars, *, numeric=False, method="groebner")`
///
/// Solve a zero-dimensional polynomial — or **rational** — system.
///
/// Rational equations
/// ------------------
/// An equation may be a ratio of polynomials in *vars*, which is the form nodal
/// analysis produces: ``solve([(Vo - Vin)/R1 + Vo*s*C], [Vo])`` →
/// ``Vin/(1 + s*R1*C)``. Each equation is put over a common denominator and the
/// numerator system is solved.
///
/// Clearing a denominator is **not** an equivalence — ``N/D = 0`` means
/// ``N = 0 and D != 0`` — so every root is re-tested against the denominators
/// that were multiplied through, and one that makes any of them vanish is
/// dropped: ``solve([x/(x-1) - 1/(x-1)], [x])`` returns ``[]``, not ``x = 1``.
/// Where the denominator still mentions a free parameter the question is not
/// decidable, and the root is returned under a ``D != 0`` hypothesis listed by
/// :func:`alkahest.solve_side_conditions` rather than under a silent assumption.
/// Surviving roots are also substituted into the equations **as you wrote
/// them**, before anything was cleared.
///
/// An equation whose denominator is identically zero (``1/(x - x)``) denotes no
/// function at all and raises ``SolverError`` with ``.code == "E-SOLVE-005"``.
///
/// Non-polynomial coefficients
/// ---------------------------
/// Only the *unknowns* must appear polynomially: a sub-expression free of them
/// (``sin(q1)``, ``cos(q1 - q2)``, ``sqrt(a)``) is a coefficient, so
/// ``solve(eom, [qdd1, qdd2])`` solves equations of motion for the
/// accelerations. Such sub-expressions are solved as opaque parameters and
/// substituted back; every answer is then checked against the equations as
/// written, and one that only exists because an identity between them was
/// invisible (``sin**2 + cos**2 == 1``) is refused with ``E-SOLVE-001``.
///
/// Transcendental equations
/// ------------------------
/// One equation in one unknown is solved in closed form, over the reals, when
/// it reduces by taking logs (``ka*exp(-ka*t) - ke*exp(-ke*t)`` →
/// ``log(ke/ka)/(ke - ka)``; ``2**x - 5``), has a Lambert-W shape
/// (``x*exp(a*x) - b``, ``a*x + b*log(x) - c``, ``x**x - c``), or is
/// ``sin``/``cos``/``tan`` of an affine argument equal to a constant. A
/// trigonometric equation returns the whole periodic family in an integer
/// symbol ``k`` (``asin(c) + 2*pi*k`` and ``pi - asin(c) + 2*pi*k``), listed as
/// ``k ∈ Integer`` by :func:`alkahest.solve_side_conditions`; with
/// ``numeric=True`` the ``k = 0`` member of each family is returned and the
/// side conditions say so. Hypotheses such as ``ke/ka > 0`` are listed there
/// too. A Lambert equation with two real roots returns both — ``lambert_w``
/// (``W₀``) and ``lambert_wm1`` (``W₋₁``): ``x*exp(x) + 1/4`` gives
/// ``W₀(-1/4)`` and ``W₋₁(-1/4)``; a symbolic argument known to be negative
/// records ``c + exp(-1) > 0``. Anything else keeps refusing with
/// ``E-SOLVE-001`` — with ``numeric=True`` the message points at
/// ``interval=(a, b)`` and :func:`alkahest.nsolve`.
///
/// Parameters
/// ----------
/// equations : list[Expr]
///     Each expression represents `p(vars) = 0`.
/// vars : list[Expr]
///     Variables to solve for (symbols). Free symbols that appear in
///     *equations* but are omitted from *vars* are treated as parameters;
///     solutions may be expressions in those symbols (e.g. ``solve([x**2 - y],
///     [x])`` → ``±sqrt(y)``).
/// numeric : bool, default False
///     Used when ``method="groebner"``: symbolic ``Expr`` values vs numbers.
///     The domain is ℂ, so a real value is a ``float`` and a non-real one a
///     Python ``complex`` (``solve([s**2 + 1], [s], numeric=True)`` →
///     ``±1j``). When Lex back-substitution refuses a degree ≥ 3 univariate
///     (``E-SOLVE-002``, see below),
///     ``numeric=True`` falls back to *complex* homotopy continuation, which
///     returns every finite root or raises ``HomotopyError`` (E-HOMOTOPY-004)
///     if a path is lost. A solution that depends on a free parameter has no
///     numeric value, so it is returned as its exact symbolic ``Expr``
///     (``solve([x - y], [x], numeric=True)`` → ``[{x: y}]``) and
///     :func:`alkahest.solve_side_conditions` says so; where no symbolic
///     solution exists (the homotopy fallback) a free parameter still raises
///     ``SolverError`` with ``.code == "E-SOLVE-006"``. A parameter-free value
///     that cannot be evaluated raises ``E-SOLVE-007``.
/// method : str, default ``"groebner"``
///     ``"groebner"`` — Lex basis + triangular back-substitution.
///     ``"homotopy"`` — total-degree homotopy continuation in ``ℂⁿ`` followed
///     by Newton projection to real tuples (always ``float`` dict values).
/// interval : (float, float), optional
///     With ``numeric=True`` and one equation in one unknown: return every
///     **real** root in ``[a, b]``, found numerically and certified (see
///     :func:`alkahest.nsolve` with ``all_in``) — the route for equations
///     with no closed form, e.g. ``solve([sin(x) - x/10], [x], numeric=True,
///     interval=(-12, 12))`` → seven roots. Each root's enclosure is listed in
///     :func:`alkahest.solve_side_conditions`. When the root list cannot be
///     proved complete (a double root, a stretch outside the equation's
///     domain) the call raises ``E-SOLVE-012`` instead.
///
/// Returns
/// -------
/// list[dict]
///     Each dict maps a variable ``Expr`` to ``Expr`` (symbolic Groebner),
///     ``float`` or ``complex`` (Groebner with ``numeric=True``), or ``float``
///     (``method="homotopy"``, which reports real roots only).
///     A univariate of degree ≥ 3 is factored over ℚ (or ℚ[params]) first;
///     each irreducible factor is solved by formula, by an even / palindromic /
///     pure-cubic reduction to radicals, or as exact ``RootOf(f, k)`` values
///     (see :func:`alkahest.root_of` for their order and evaluation). An
///     irreducible factor of degree ≥ 3 that still involves a parameter, or has
///     algebraic-number coefficients, raises ``E-SOLVE-002``.
///     Solutions are a *set*: a double root is one entry, not two. Every
///     parameter-free tuple has been substituted back into the equations you
///     passed and could not be shown to violate them. A tuple containing a free
///     parameter is the *generic* solution: it has been substituted back and its
///     residual is identically zero in the parameters (equations that factor
///     are solved factor by factor, so equilibrium systems are complete). It
///     holds under the non-vanishing hypotheses reported by
///     :func:`alkahest.solve_side_conditions` — ``solve([a*x - b], [x])`` is
///     ``b/a`` *for* ``a ≠ 0``, and that condition is listed there. An unknown
///     declared ``Positive``, ``NonNegative``, ``NonZero`` or ``Integer`` gets no
///     value provably outside its domain.
/// GroebnerBasis
///     When ``method="groebner"`` and no finite solution list could be
///     produced — usually a positive-dimensional ideal, but also when the
///     Lex basis admits no complete triangular elimination in *vars*. It is
///     "here is the ideal" rather than a claim that the solutions are
///     infinite.
#[cfg(feature = "groebner")]
#[pyfunction]
#[pyo3(name = "solve", signature = (equations, vars, *, numeric = false, method = "groebner", interval = None, domain = None))]
fn py_solve(
    py: Python<'_>,
    equations: Vec<PyRef<PyExpr>>,
    vars: Vec<PyRef<PyExpr>>,
    numeric: bool,
    method: &str,
    interval: Option<(f64, f64)>,
    domain: Option<&str>,
) -> PyResult<Py<PyAny>> {
    // `solve_side_conditions()` / `solve_proof_status()` describe *this* call,
    // whichever way it returns — including the paths below that never reach
    // the symbolic solver (homotopy, transcendental) and the refusals before
    // any solver runs.
    let _call = SolveCall::start();
    // `domain="complex"` asks the transcendental paths for complex solutions
    // (`exp(x) = c` → `log c + 2πik`); the polynomial path is complex anyway.
    let complex = match domain {
        None | Some("real") => false,
        Some("complex") => true,
        Some(other) => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "domain must be 'real', 'complex', or None, got {other:?}"
            )))
        }
    };
    let in_domain = |f: &mut dyn FnMut()| {
        if complex {
            alkahest_core::solver::with_complex_domain(f)
        } else {
            f()
        }
    };
    same_pool!("solve"; equations, vars);
    if equations.is_empty() || vars.is_empty() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "solve requires at least one equation and one variable",
        ));
    }
    let pool_py = equations[0].pool.clone_ref(py);
    let eq_ids: Vec<ExprId> = equations.iter().map(|e| e.id).collect();
    let var_ids: Vec<ExprId> = vars.iter().map(|v| v.id).collect();
    alkahest_core::check_expr_depths(&pool_py.borrow(py).inner, &eq_ids)
        .map_err(depth_error_to_py)?;

    if method == "homotopy" {
        let opts = HomotopyOpts::default();
        let pts = {
            let pool = pool_py.borrow(py);
            // GIL released for the core call; see `py_integrate`.
            let (eqs, vs, pool, opts) = (&eq_ids, &var_ids, &pool.inner, &opts);
            py.detach(|| solve_numerical(eqs, vs, pool, opts))
        };
        return match pts {
            Err(e) => Err(homotopy_err_to_py(e)),
            Ok(points) => {
                let list = pyo3::types::PyList::empty(py);
                for p in points {
                    let d = pyo3::types::PyDict::new(py);
                    for (i, &val) in p.coordinates.iter().enumerate() {
                        let var_expr = PyExpr {
                            id: var_ids[i],
                            pool: pool_py.clone_ref(py),
                        };
                        d.set_item(var_expr.into_py_any(py)?, val)?;
                    }
                    list.append(d)?;
                }
                Ok(list.into())
            }
        };
    }

    if method != "groebner" {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "unknown solve method: {method:?} (expected 'groebner' or 'homotopy')"
        )));
    }

    // `interval=(a, b)`: every real root in [a, b], isolated numerically and
    // certified (see `nsolve_all`) — the route for equations with no closed
    // form. A root list that cannot be proved complete is refused.
    if let Some((a, b)) = interval {
        if complex {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "solve(..., interval=(a, b)) isolates real roots; it cannot be combined with \
                 domain='complex'",
            ));
        }
        if !numeric {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "solve(..., interval=(a, b)) isolates roots numerically; pass numeric=True",
            ));
        }
        if eq_ids.len() != 1 || var_ids.len() != 1 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "solve(..., interval=(a, b)) isolates the real roots of one equation in one \
                 unknown",
            ));
        }
        return solve_in_interval(py, &pool_py, eq_ids[0], var_ids[0], a, b);
    }

    // Transcendental pre-processing: for a single equation in a single unknown
    // containing exp/log/Lambert-W/trig, try the scoped closed-form solver before
    // handing off to the polynomial path (which would reject any transcendental).
    // On `Unsupported` we fall straight through to `solve_polynomial_system`.
    let mut transcendental_refusal: Option<String> = None;
    if eq_ids.len() == 1 && var_ids.len() == 1 {
        let trans = {
            let pool = pool_py.borrow(py);
            let (eq, v, pool) = (eq_ids[0], var_ids[0], &pool.inner);
            py.detach(|| {
                let mut out = None;
                in_domain(&mut || out = Some(solve_transcendental(eq, v, pool)));
                out.expect("ran")
            })
        };
        if let TranscendentalOutcome::Solved(mut values) = trans {
            // What the closed form assumed (`kₑ/kₐ > 0`, `kₑ − kₐ ≠ 0`, the
            // `k ∈ Integer` index of a periodic family) is reported exactly as
            // the polynomial path's hypotheses are.
            let pool = pool_py.borrow(py);
            let conds = alkahest_core::solver::take_solve_side_conditions();
            let mut rendered: Vec<String> = conds
                .iter()
                .map(|c| c.display_with(&pool.inner).to_string())
                .collect();
            if numeric {
                // A periodic family has no single numeric value: report the
                // `k = 0` member of each family and say so beside the result.
                let indices: Vec<ExprId> = conds
                    .iter()
                    .filter_map(|c| match c {
                        alkahest_core::SideCondition::InDomain(
                            k,
                            alkahest_core::Domain::Integer,
                        ) => Some(*k),
                        _ => None,
                    })
                    .collect();
                if !indices.is_empty() {
                    let zero = pool.inner.integer(0_i32);
                    let map: std::collections::HashMap<ExprId, ExprId> =
                        indices.iter().map(|&k| (k, zero)).collect();
                    values = values
                        .into_iter()
                        .map(|v| alkahest_core::subs(v, &map, &pool.inner))
                        .collect();
                    for &k in &indices {
                        rendered.push(format!(
                            "numeric=True reports the {} = 0 member of each periodic family; \
                             solve without numeric=True for the whole set",
                            pool.inner.display(k)
                        ));
                    }
                }
            }
            SOLVE_SIDE_CONDITIONS.with(|c| *c.borrow_mut() = rendered);
            drop(pool);
            // Each value is a solution for the single variable.
            let solutions: Vec<Vec<ExprId>> = values.into_iter().map(|v| vec![v]).collect();
            let result: Result<SolutionSet, alkahest_core::SolverError> =
                Ok(SolutionSet::Finite(solutions));
            return finite_solutions_to_py(
                py,
                result,
                SideChannel::default(),
                &pool_py,
                &var_ids,
                &var_ids,
                numeric,
            );
        }
        transcendental_refusal = alkahest_core::solver::take_transcendental_refusal();
    }

    let result = {
        let pool = pool_py.borrow(py);
        // GIL released for the core call; see `py_integrate`. The side
        // conditions it records are thread-local and drained just below, on
        // this same thread.
        let (eqs, vs, pool_ref) = (eq_ids.clone(), var_ids.clone(), &pool.inner);
        let (r, side) = core_call(|| {
            py.detach(move || {
                let mut out = None;
                let mut job = Some((eqs, vs));
                in_domain(&mut || {
                    if let Some((e, v)) = job.take() {
                        out = Some(solve_polynomial_system(e, v, pool_ref));
                    }
                });
                out.expect("ran")
            })
        });
        // Whatever the back-substitution had to assume about a parametric
        // leading coefficient, rendered while the pool is in hand — see
        // `py_solve_side_conditions`. A system solved through invertible
        // functions may carry periodic families; with `numeric=True` their
        // `k = 0` members are reported, as for one equation.
        let indices = capture_solve_side_conditions(&pool.inner);
        let r = match r {
            Ok(SolutionSet::Finite(sols)) if numeric && !indices.is_empty() => {
                let zero = pool.inner.integer(0_i32);
                let map: std::collections::HashMap<ExprId, ExprId> =
                    indices.iter().map(|&k| (k, zero)).collect();
                let sols = sols
                    .into_iter()
                    .map(|s| {
                        s.into_iter()
                            .map(|v| alkahest_core::subs(v, &map, &pool.inner))
                            .collect()
                    })
                    .collect();
                let notes: Vec<String> = indices
                    .iter()
                    .map(|&k| {
                        format!(
                            "numeric=True reports the {} = 0 member of each periodic family; \
                             solve without numeric=True for the whole set",
                            pool.inner.display(k)
                        )
                    })
                    .collect();
                SOLVE_SIDE_CONDITIONS.with(|c| c.borrow_mut().extend(notes));
                Ok(SolutionSet::Finite(sols))
            }
            other => other,
        };
        (r, side)
    };
    let (result, mut side) = result;
    // The transcendental slice recognised the equation but declined it for a
    // stated reason (a missing W₋₁ root); that reason, not "exp is not a
    // polynomial", is the refusal the caller should read.
    let result = match (result, transcendental_refusal) {
        (Err(alkahest_core::SolverError::NotPolynomial(_)), Some(why)) => {
            Err(alkahest_core::SolverError::NotPolynomial(why))
        }
        (r, _) => r,
    };
    // A single equation with no closed form: with numeric=True, point at the
    // certified numeric route rather than leaving the refusal bare.
    let result = match result {
        Err(alkahest_core::SolverError::NotPolynomial(why))
            if numeric && eq_ids.len() == 1 && var_ids.len() == 1 =>
        {
            // The out-of-band reasons `finite_solutions_to_py` would recover
            // (a budget stop, an identically-undefined equation) win.
            if let Some(err) = side.budget_err(py) {
                return Err(err);
            }
            if let Some(r) = side.undefined_equation.take() {
                let exc = py.get_type::<PySolverError>();
                return Err(make_structured_err(py, &exc, &r));
            }
            Err(alkahest_core::SolverError::NotPolynomial(format!(
                "{why}; numeric=True has no closed form to evaluate here — pass \
                 interval=(a, b) to isolate the real roots in [a, b] numerically (certified), \
                 or use alkahest.nsolve"
            )))
        }
        r => r,
    };

    // B5: `numeric=True` means the caller accepts numbers — when Lex
    // back-substitution hits a degree > 2 univariate, fall through to homotopy
    // instead of raising. The default domain is ℂ, so this is the *complex*
    // continuation: the real-only `solve_numerical` used to be called here and
    // silently dropped every non-real root (`s**4 + 1` → `[]`).
    if numeric {
        if let Err(alkahest_core::SolverError::HighDegree(_)) = &result {
            let params = {
                let pool = pool_py.borrow(py);
                alkahest_core::solver::collect_parameters(&eq_ids, &var_ids, &pool.inner)
                    .into_iter()
                    .map(|p| pool.inner.display(p).to_string())
                    .collect::<Vec<_>>()
            };
            if !params.is_empty() {
                let refusal =
                    alkahest_core::solver::NumericSolveRefusal::free_parameter(&params.join(", "));
                let exc = py.get_type::<PySolverError>();
                return Err(make_structured_err(py, &exc, &refusal));
            }
            let opts = HomotopyOpts::default();
            let pts = {
                let pool = pool_py.borrow(py);
                let (eqs, vs, pool, opts) = (&eq_ids, &var_ids, &pool.inner, &opts);
                py.detach(|| alkahest_core::solver::solve_numerical_complex(eqs, vs, pool, opts))
            };
            return match pts {
                Err(e) => Err(homotopy_err_to_py(e)),
                Ok(points) => {
                    let list = pyo3::types::PyList::empty(py);
                    for p in points {
                        let d = pyo3::types::PyDict::new(py);
                        for (i, &val) in p.iter().enumerate() {
                            let var_expr = PyExpr {
                                id: var_ids[i],
                                pool: pool_py.clone_ref(py),
                            };
                            d.set_item(var_expr.into_py_any(py)?, complex_value_to_py(py, val))?;
                        }
                        list.append(d)?;
                    }
                    Ok(list.into())
                }
            };
        }
    }

    // A `Parametric` basis is indexed by the solve variables *followed by* the
    // free parameters — the same concatenation `solve_polynomial_system` builds
    // its exponent vectors from. Without it the returned basis cannot be read.
    let basis_var_ids: Vec<ExprId> = {
        let pool = pool_py.borrow(py);
        let mut all = var_ids.clone();
        all.extend(alkahest_core::solver::collect_parameters(
            &eq_ids,
            &var_ids,
            &pool.inner,
        ));
        all
    };
    finite_solutions_to_py(
        py,
        result,
        side,
        &pool_py,
        &var_ids,
        &basis_var_ids,
        numeric,
    )
}

#[cfg(feature = "groebner")]
thread_local! {
    /// Hypotheses recorded by the most recent `solve` on this thread, rendered
    /// against the pool that call used.
    static SOLVE_SIDE_CONDITIONS: std::cell::RefCell<Vec<String>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(feature = "groebner")]
thread_local! {
    /// The most recent `solve` on this thread saw a probabilistic basis.
    static SOLVE_PROBABILISTIC: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The `solve` channel for one call, from its first line to its last.
///
/// Starting it empties both ends of the channel (the core's report and the
/// rendered copies here), so a call refused before it reaches any solver — a
/// bad `domain`, an over-deep equation — leaves no earlier call's hypotheses
/// or proof status readable. Dropping it, on every return path, takes the
/// proof status the core published while the call ran, so
/// [`py_solve_proof_status`] describes this call and no core solve that runs
/// later (inside some other binding) can change what it reports.
#[cfg(feature = "groebner")]
struct SolveCall(());

#[cfg(feature = "groebner")]
impl SolveCall {
    fn start() -> Self {
        let _ = alkahest_core::solver::take_solve_side_conditions();
        let _ = alkahest_core::solver::take_solve_proof_status();
        SOLVE_SIDE_CONDITIONS.with(|c| c.borrow_mut().clear());
        SOLVE_PROBABILISTIC.with(|c| c.set(false));
        SolveCall(())
    }
}

#[cfg(feature = "groebner")]
impl Drop for SolveCall {
    fn drop(&mut self) {
        use alkahest_core::poly::groebner::GroebnerProofStatus as Status;
        if alkahest_core::solver::take_solve_proof_status() == Status::Probabilistic {
            SOLVE_PROBABILISTIC.with(|c| c.set(true));
        }
    }
}

/// Render the hypotheses the core solver just assumed, for
/// [`py_solve_side_conditions`].
#[cfg(feature = "groebner")]
///
/// Returns the integer indices of any periodic families among them.
fn capture_solve_side_conditions(pool: &alkahest_core::ExprPool) -> Vec<ExprId> {
    let conds = alkahest_core::solver::take_solve_side_conditions();
    let rendered: Vec<String> = conds
        .iter()
        .map(|c| c.display_with(pool).to_string())
        .collect();
    SOLVE_SIDE_CONDITIONS.with(|c| *c.borrow_mut() = rendered);
    conds
        .iter()
        .filter_map(|c| match c {
            alkahest_core::SideCondition::InDomain(k, alkahest_core::Domain::Integer) => Some(*k),
            _ => None,
        })
        .collect()
}

/// `alkahest.solve_side_conditions() -> list[str]`
///
/// The hypotheses the most recent :func:`alkahest.solve` on this thread
/// **assumed** in order to return the solutions it did — one string per
/// condition, e.g. ``"a ≠ 0"``.
///
/// Two things land here. A leading coefficient the back-substitution divided by
/// without being able to decide it, and — for a rational equation — a
/// denominator that was cleared and whose vanishing at the returned root could
/// not be decided either. ``solve([(Vo - Vin)/R1 + Vo*s*C], [Vo])`` lists
/// ``R1 ≠ 0``: at ``R1 = 0`` the equation you wrote has no value at all, so the
/// answer is the answer *for* ``R1 ≠ 0``. Declaring the symbol positive
/// (``pool.symbol("R1", "positive")``) discharges that condition instead of
/// reporting it.
///
/// ``solve([a*x - b], [x])`` returns ``b/a``, which is the solution *for
/// ``a ≠ 0``*: at ``a = 0`` the equation reads ``-b = 0``, so there is either no
/// solution (``b ≠ 0``) or every ``x`` (``b = 0``), and neither of those is
/// ``b/a``. That generic-parameter reading is deliberate and useful: the tuple
/// is checked to be a solution for generic parameter values, and the
/// hypotheses listed here — those of the branches that were kept, factored —
/// say where it stops being one. A value of an unknown declared ``Positive``
/// (etc.) whose membership depends on a parameter is listed too (``a > 0``).
///
/// This mirrors ``DerivedResult.verification["side_conditions"]`` and
/// :attr:`alkahest.ZeilbergerCertificate.side_conditions`; ``solve`` returns
/// plain ``dict`` s, which cannot carry the attribute, so it is reported beside
/// the result instead.
///
/// An empty list means the solver *proved* every coefficient it divided by to
/// be non-zero — not that it did not look. Reset by each ``solve`` call, so
/// read it before the next one; repeated reads of the same call agree.
#[cfg(feature = "groebner")]
#[pyfunction]
#[pyo3(name = "solve_side_conditions")]
fn py_solve_side_conditions() -> Vec<String> {
    SOLVE_SIDE_CONDITIONS.with(|c| c.borrow().clone())
}

/// `alkahest.solve_proof_status() -> str`
///
/// How sure the most recent :func:`alkahest.solve` on this thread is that its
/// answer is **complete**: ``"proved"`` or ``"probabilistic"``.
///
/// Every tuple ``solve`` returns has been substituted back into your equations,
/// so the tuples are solutions whichever this says. ``"probabilistic"`` means the
/// list came from a Gröbner basis with that
/// :attr:`~GroebnerBasis.proof_status`: in principle a solution could be missing,
/// with the chance described there. ``"proved"`` means no such basis was used,
/// or that the basis was proved. An inconsistent system's ``[]`` is ``"proved"``:
/// the ``{1}`` basis behind it has its own proof, by a homogenised run of the
/// engine (Buchberger if that is inconclusive), which an active ``Budget`` can
/// stop with ``BudgetExceededError``.
///
/// Reset by each ``solve`` call, like :func:`alkahest.solve_side_conditions`.
#[cfg(feature = "groebner")]
#[pyfunction]
#[pyo3(name = "solve_proof_status")]
fn py_solve_proof_status() -> &'static str {
    use alkahest_core::poly::groebner::GroebnerProofStatus as Status;
    // Set by the `SolveCall` of the latest `solve` as it returned.
    if SOLVE_PROBABILISTIC.with(|c| c.get()) {
        Status::Probabilistic.as_str()
    } else {
        Status::Proved.as_str()
    }
}

/// A numeric root returned by :func:`alkahest.nsolve`, with an enclosure and
/// a statement of what the enclosure proves.
///
/// ``status`` is ``"verified"`` (exactly one root lies in ``[lo, hi]``: a sign
/// change proved in 128-bit ball arithmetic and an interval enclosure of the
/// derivative that excludes zero), ``"exists"`` (a root lies in ``[lo, hi]``,
/// uniqueness not proved) or ``"heuristic"`` (the ``f64`` iterate only —
/// ``lo == hi == value``). ``float(root)`` is ``root.value``.
#[cfg(feature = "groebner")]
#[pyclass(name = "NumericRoot", frozen)]
struct PyNumericRoot {
    inner: alkahest_core::solver::NumericRoot,
}

#[cfg(feature = "groebner")]
#[pymethods]
impl PyNumericRoot {
    /// The ``f64`` approximation (inside the enclosure).
    #[getter]
    fn value(&self) -> f64 {
        self.inner.value
    }

    /// Lower end of the enclosure.
    #[getter]
    fn lo(&self) -> f64 {
        self.inner.lo
    }

    /// Upper end of the enclosure.
    #[getter]
    fn hi(&self) -> f64 {
        self.inner.hi
    }

    /// ``(lo, hi)``.
    #[getter]
    fn enclosure(&self) -> (f64, f64) {
        (self.inner.lo, self.inner.hi)
    }

    /// ``"verified"``, ``"exists"`` or ``"heuristic"``.
    #[getter]
    fn status(&self) -> &'static str {
        self.inner.status.as_str()
    }

    /// ``True`` when ``status == "verified"``.
    #[getter]
    fn verified(&self) -> bool {
        self.inner.status == alkahest_core::solver::RootStatus::Verified
    }

    fn __float__(&self) -> f64 {
        self.inner.value
    }

    fn __repr__(&self) -> String {
        format!(
            "NumericRoot({:?}, enclosure=[{:?}, {:?}], status='{}')",
            self.inner.value,
            self.inner.lo,
            self.inner.hi,
            self.inner.status.as_str()
        )
    }
}

/// Every real root of an equation in an interval, from
/// ``alkahest.nsolve(eq, x, all_in=(a, b))``.
///
/// ``roots`` lists :class:`NumericRoot` values in increasing order, each
/// ``"verified"`` with a disjoint enclosure. ``unresolved`` lists the
/// sub-intervals ``(lo, hi)`` that could neither be excluded nor shown to hold
/// exactly one root — a multiple root (``(x - 1)**2``), a tangency, a stretch
/// outside the equation's domain. ``complete`` is ``True`` exactly when
/// ``unresolved`` is empty, i.e. when ``roots`` is provably the whole list.
/// Indexing, ``len`` and iteration go over ``roots``.
#[cfg(feature = "groebner")]
#[pyclass(name = "RootIsolation", frozen)]
struct PyRootIsolation {
    inner: alkahest_core::solver::RootIsolation,
}

#[cfg(feature = "groebner")]
#[pymethods]
impl PyRootIsolation {
    #[getter]
    fn roots(&self) -> Vec<PyNumericRoot> {
        self.inner
            .roots
            .iter()
            .map(|r| PyNumericRoot { inner: r.clone() })
            .collect()
    }

    #[getter]
    fn unresolved(&self) -> Vec<(f64, f64)> {
        self.inner.unresolved.clone()
    }

    #[getter]
    fn complete(&self) -> bool {
        self.inner.is_complete()
    }

    fn __len__(&self) -> usize {
        self.inner.roots.len()
    }

    fn __getitem__(&self, i: isize) -> PyResult<PyNumericRoot> {
        let n = self.inner.roots.len() as isize;
        let j = if i < 0 { i + n } else { i };
        if j < 0 || j >= n {
            return Err(pyo3::exceptions::PyIndexError::new_err(
                "RootIsolation index out of range",
            ));
        }
        Ok(PyNumericRoot {
            inner: self.inner.roots[j as usize].clone(),
        })
    }

    fn __repr__(&self) -> String {
        let vals: Vec<String> = self
            .inner
            .roots
            .iter()
            .map(|r| format!("{:?}", r.value))
            .collect();
        format!(
            "RootIsolation(roots=[{}], unresolved={:?}, complete={})",
            vals.join(", "),
            self.inner.unresolved,
            if self.inner.is_complete() {
                "True"
            } else {
                "False"
            }
        )
    }
}

/// An `NsolveError` (or the budget stop behind it) as a Python exception.
#[cfg(feature = "groebner")]
fn nsolve_err_to_py(
    py: Python<'_>,
    e: alkahest_core::solver::NsolveError,
    mut side: SideChannel,
) -> PyErr {
    if let Some(err) = side.budget_err(py) {
        return err;
    }
    let exc = py.get_type::<PySolverError>();
    make_structured_err(py, &exc, &e)
}

/// `solve([eq], [x], numeric=True, interval=(a, b))`: the certified real roots
/// in `[a, b]` as `[{x: value}, …]`, with each enclosure reported through
/// `solve_side_conditions()`. Refuses (`E-SOLVE-012`) unless the list is
/// provably complete.
#[cfg(feature = "groebner")]
fn solve_in_interval(
    py: Python<'_>,
    pool_py: &Py<PyExprPool>,
    eq: ExprId,
    var: ExprId,
    a: f64,
    b: f64,
) -> PyResult<Py<PyAny>> {
    let pool = pool_py.borrow(py);
    let pool_ref = &pool.inner;
    let (iso, side) =
        core_call(|| py.detach(|| alkahest_core::solver::nsolve_all(eq, var, a, b, pool_ref)));
    let iso = iso.map_err(|e| nsolve_err_to_py(py, e, side))?;
    if !iso.is_complete() {
        return Err(nsolve_err_to_py(
            py,
            alkahest_core::solver::NsolveError::incomplete(&iso),
            SideChannel::default(),
        ));
    }
    let name = pool.inner.display(var).to_string();
    let mut notes = vec![format!(
        "numeric=True with interval=({a}, {b}): the real roots in [{a}, {b}] only, each \
         proved unique in its enclosure (sign change and a derivative enclosure excluding 0, \
         in ball arithmetic); the list is complete"
    )];
    let list = pyo3::types::PyList::empty(py);
    for r in &iso.roots {
        notes.push(format!("{name} = {:?} ∈ [{:?}, {:?}]", r.value, r.lo, r.hi));
        let d = pyo3::types::PyDict::new(py);
        let key = PyExpr {
            id: var,
            pool: pool_py.clone_ref(py),
        };
        d.set_item(key.into_py_any(py)?, r.value)?;
        list.append(d)?;
    }
    SOLVE_SIDE_CONDITIONS.with(|c| *c.borrow_mut() = notes);
    Ok(list.into())
}

/// `alkahest.nsolve(equation, x, *, bracket=None, x0=None, all_in=None)`
///
/// Numeric real root(s) of ``equation = 0`` in the symbol ``x``, for
/// equations with no closed form — implied volatility ``BS(sigma) - price``,
/// ``cos(x) - x``, ``sin(x) - x/10``. Every other symbol must already have a
/// value (substitute it first). Pass exactly one of:
///
/// bracket : (float, float)
///     ``(a, b)`` with ``f(a)``, ``f(b)`` of opposite sign. Brent's method;
///     always converges, to a root in ``[a, b]``. Returns a :class:`NumericRoot`.
/// x0 : float
///     A starting point. Damped Newton; which root it reaches depends on
///     ``x0``. Returns a :class:`NumericRoot`.
/// all_in : (float, float)
///     Every real root in ``[a, b]``, by subdivision with ball-arithmetic
///     exclusion and an interval-derivative (monotonicity) test. Returns a
///     :class:`RootIsolation`; its ``roots`` are all ``"verified"``, and it is
///     ``complete`` unless some sub-interval (a double root, a stretch outside
///     the domain) could not be settled — those are listed in ``unresolved``,
///     never guessed at. Needs an equation built from smooth functions (no
///     ``abs``/``floor``/``Piecewise`` of ``x``).
///
/// Each root carries an enclosure ``[lo, hi]`` and a ``status``: the search
/// runs in ``f64``, then the enclosure is *proved* in 128-bit outward-rounded
/// ball arithmetic — ``"verified"`` means ``f`` changes sign across
/// ``[lo, hi]`` and its derivative's enclosure excludes zero there, so exactly
/// one root lies inside; ``"exists"`` drops uniqueness; ``"heuristic"`` is the
/// bare iterate (a double root, a non-smooth equation). Loops honour an active
/// :class:`Budget`.
///
/// Raises
/// ------
/// SolverError
///     ``E-SOLVE-009`` — a free parameter, an empty/non-finite interval, a
///     bracket without a sign change, ``all_in`` on a non-smooth equation;
///     ``E-SOLVE-012`` — Newton/Brent did not converge or the equation has no
///     real value where the search needed one.
/// BudgetExceededError
///     The active budget stopped the search.
///
/// Example::
///
///     >>> r = alkahest.nsolve(alkahest.cos(x) - x, x, bracket=(0, 1))
///     >>> r.value, r.status
///     (0.7390851332151607, 'verified')
///     >>> len(alkahest.nsolve(alkahest.sin(x) - x / 10, x, all_in=(-12, 12)))
///     7
#[cfg(feature = "groebner")]
#[pyfunction]
#[pyo3(name = "nsolve", signature = (equation, x, *, bracket = None, x0 = None, all_in = None))]
fn py_nsolve(
    py: Python<'_>,
    equation: PyRef<PyExpr>,
    x: PyRef<PyExpr>,
    bracket: Option<(f64, f64)>,
    x0: Option<f64>,
    all_in: Option<(f64, f64)>,
) -> PyResult<Py<PyAny>> {
    same_pool!("nsolve"; equation, x);
    let given = bracket.is_some() as u8 + x0.is_some() as u8 + all_in.is_some() as u8;
    if given != 1 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "nsolve needs exactly one of bracket=(a, b), x0=..., all_in=(a, b)",
        ));
    }
    let pool_py = equation.pool.clone_ref(py);
    let (eq, var) = (equation.id, x.id);
    let pool = pool_py.borrow(py);
    let pool_ref = &pool.inner;
    if let Some((a, b)) = all_in {
        let (r, side) =
            core_call(|| py.detach(|| alkahest_core::solver::nsolve_all(eq, var, a, b, pool_ref)));
        return match r {
            Ok(iso) => Ok(PyRootIsolation { inner: iso }.into_py_any(py)?),
            Err(e) => Err(nsolve_err_to_py(py, e, side)),
        };
    }
    let start = match (bracket, x0) {
        (Some((a, b)), _) => alkahest_core::solver::NsolveStart::Bracket(a, b),
        (_, Some(x0)) => alkahest_core::solver::NsolveStart::Guess(x0),
        _ => unreachable!("exactly one start was checked above"),
    };
    let (r, side) =
        core_call(|| py.detach(|| alkahest_core::solver::nsolve(eq, var, start, pool_ref)));
    match r {
        Ok(root) => Ok(PyNumericRoot { inner: root }.into_py_any(py)?),
        Err(e) => Err(nsolve_err_to_py(py, e, side)),
    }
}

/// Shared formatting for a [`SolutionSet`] result into the Python return shape
/// (list of dicts, a `GroebnerBasis`, or a structured error).
/// A numeric solution component as Python sees it: `float` when it is real,
/// `complex` otherwise.
#[cfg(feature = "groebner")]
fn complex_value_to_py(py: Python<'_>, v: alkahest_core::ComplexF64) -> Py<PyAny> {
    if v.im == 0.0 {
        v.re.to_py_any(py)
    } else {
        pyo3::types::PyComplex::from_doubles(py, v.re, v.im).to_py_any(py)
    }
}

#[cfg(feature = "groebner")]
fn finite_solutions_to_py(
    py: Python<'_>,
    result: Result<SolutionSet, alkahest_core::SolverError>,
    mut side: SideChannel,
    pool_py: &Py<PyExprPool>,
    var_ids: &[ExprId],
    basis_var_ids: &[ExprId],
    numeric: bool,
) -> PyResult<Py<PyAny>> {
    match result {
        Err(e) => Python::attach(|py2| {
            let exc_type = py2.get_type::<PySolverError>();
            // An equation whose denominator is identically zero is reported as
            // `NotPolynomial` (the enum is public and exhaustive) with the real
            // reason recorded out of band — the same arrangement `triangularize`
            // uses for `E-SOLVE-004`. Recover it so the refusal raises its own
            // `E-SOLVE-005` instead of `E-SOLVE-001`, which means something else:
            // a well-defined equation that is merely not rational in the unknowns.
            if matches!(e, alkahest_core::SolverError::NotPolynomial(_)) {
                // A budget stop travels the same way (see
                // `solve_polynomial_system`'s "Budget" section).
                if let Some(err) = side.budget_err(py2) {
                    return Err(err);
                }
                if let Some(r) = side.undefined_equation.take() {
                    return Err(make_structured_err(py2, &exc_type, &r));
                }
            }
            Err(make_structured_err(py2, &exc_type, &e))
        }),
        Ok(SolutionSet::NoSolution) => Ok(pyo3::types::PyList::empty(py).into()),
        Ok(SolutionSet::Parametric(gb)) => Ok(PyGroebnerBasis {
            inner: gb,
            pool: Some(pool_py.clone_ref(py)),
            var_ids: basis_var_ids.to_vec(),
        }
        .into_py_any(py)?),
        Ok(SolutionSet::Finite(solutions)) => {
            let list = pyo3::types::PyList::empty(py);
            let pool = pool_py.borrow(py);
            // Symbolic solutions are simplified before hand-off. Sibling roots
            // (±√disc) and per-variable back-substitutions share large
            // subexpressions, so simplify them as one batch with a shared memo
            // rather than re-simplifying common subtrees once per value.
            let simplified: Vec<Vec<ExprId>> = if numeric {
                Vec::new()
            } else {
                let flat: Vec<ExprId> = solutions.iter().flatten().copied().collect();
                let mut out = core_simplify_batch(&flat, &pool.inner)
                    .into_iter()
                    .map(|d| d.value);
                solutions
                    .iter()
                    .map(|sol| (0..sol.len()).map(|_| out.next().unwrap()).collect())
                    .collect()
            };
            // Numeric values are taken over ℂ (the default domain): a value the
            // real interpreter cannot produce used to become NaN — `±i` came
            // back as `[nan, nan]` and a parametric `x = y` as `x = nan`. Now a
            // non-real root is a Python `complex`, and a value that is not a
            // number at all refuses the call (E-SOLVE-006 / E-SOLVE-007).
            //
            // A value that depends on a free parameter (`solve([x - y], [x])`
            // → `x = y`) has no numeric value but *is* the exact solution, so
            // numeric=True returns it symbolically and says so in
            // `solve_side_conditions()` rather than refusing (E-SOLVE-006 is
            // kept for the paths with no symbolic solution to fall back to).
            let mut symbolic_fallback: Vec<(usize, usize, ExprId)> = Vec::new();
            let mut fallback_params: std::collections::BTreeSet<String> = Default::default();
            let numeric_values: Vec<Vec<Option<alkahest_core::ComplexF64>>> = if numeric {
                let mut rows = Vec::with_capacity(solutions.len());
                for (s, sol) in solutions.iter().enumerate() {
                    let mut row = Vec::with_capacity(sol.len());
                    for (i, &v) in sol.iter().enumerate() {
                        match alkahest_core::solver::numeric_value(v, &pool.inner) {
                            Ok(c) => row.push(Some(c)),
                            Err(refusal) if refusal.code() == "E-SOLVE-006" => {
                                for p in alkahest_core::poly::collect_free_vars(v, &pool.inner) {
                                    if !var_ids.contains(&p) {
                                        fallback_params.insert(pool.inner.display(p).to_string());
                                    }
                                }
                                symbolic_fallback.push((s, i, v));
                                row.push(None);
                            }
                            Err(refusal) => {
                                let exc = py.get_type::<PySolverError>();
                                return Err(make_structured_err(py, &exc, &refusal));
                            }
                        }
                    }
                    rows.push(row);
                }
                rows
            } else {
                Vec::new()
            };
            let fallback_values: std::collections::HashMap<(usize, usize), ExprId> = {
                let flat: Vec<ExprId> = symbolic_fallback.iter().map(|&(_, _, v)| v).collect();
                symbolic_fallback
                    .iter()
                    .zip(core_simplify_batch(&flat, &pool.inner))
                    .map(|(&(s, i, _), d)| ((s, i), d.value))
                    .collect()
            };
            if !fallback_values.is_empty() {
                let names: Vec<String> = fallback_params.into_iter().collect();
                SOLVE_SIDE_CONDITIONS.with(|c| {
                    c.borrow_mut().push(format!(
                        "numeric=True: the solution depends on the free parameter(s) {} and is \
                         returned symbolically (exact); substitute values for them to get numbers",
                        names.join(", ")
                    ))
                });
            }
            for (s, sol) in solutions.iter().enumerate() {
                let d = pyo3::types::PyDict::new(py);
                for (i, _) in sol.iter().enumerate() {
                    let var_expr = PyExpr {
                        id: var_ids[i],
                        pool: pool_py.clone_ref(py),
                    };
                    if numeric {
                        match numeric_values[s][i] {
                            Some(c) => {
                                d.set_item(var_expr.into_py_any(py)?, complex_value_to_py(py, c))?
                            }
                            None => {
                                let val_expr = PyExpr {
                                    id: fallback_values[&(s, i)],
                                    pool: pool_py.clone_ref(py),
                                };
                                d.set_item(var_expr.into_py_any(py)?, val_expr.into_py_any(py)?)?;
                            }
                        }
                    } else {
                        let val_expr = PyExpr {
                            id: simplified[s][i],
                            pool: pool_py.clone_ref(py),
                        };
                        d.set_item(var_expr.into_py_any(py)?, val_expr.into_py_any(py)?)?;
                    }
                }
                list.append(d)?;
            }
            Ok(list.into())
        }
    }
}

// ---------------------------------------------------------------------------
// V2-11 — Regular chains / triangular decomposition
// ---------------------------------------------------------------------------

#[cfg(feature = "groebner")]
/// One triangular component of a decomposition, as returned by
/// :func:`triangularize`.
///
/// The component's polynomials are :class:`GbPoly`; each carries the variable
/// ordering :func:`triangularize` was called with, so ``p.to_expr()`` reads it
/// back as an :class:`Expr`.
#[pyclass(name = "RegularChain")]
struct PyRegularChain {
    inner: RegularChain,
    pool: Option<Py<PyExprPool>>,
    var_ids: Vec<ExprId>,
}

#[cfg(feature = "groebner")]
#[pymethods]
impl PyRegularChain {
    #[getter]
    fn n_vars(&self) -> usize {
        self.inner.n_vars
    }

    /// Gröbner-style polynomial tiles (``GbPoly``), ascending by main variable.
    ///
    /// Each tile knows the variables it is written over, so
    /// ``[p.to_expr() for p in chain.polys()]`` gives the triangular system as
    /// :class:`Expr` (see :meth:`to_exprs`).
    fn polys(&self, py: Python<'_>) -> Vec<PyGbPoly> {
        self.inner
            .polys
            .iter()
            .map(|p| PyGbPoly::with_ctx(py, p.clone(), self.pool.as_ref(), &self.var_ids))
            .collect()
    }

    /// The variables the chain is written over, in exponent-slot order.
    fn variables(&self, py: Python<'_>) -> Vec<PyExpr> {
        match &self.pool {
            None => vec![],
            Some(pool) => self
                .var_ids
                .iter()
                .map(|&id| PyExpr {
                    id,
                    pool: pool.clone_ref(py),
                })
                .collect(),
        }
    }

    /// The triangular system as :class:`Expr`, each meaning ``p = 0``.
    fn to_exprs(&self, py: Python<'_>) -> PyResult<Vec<PyExpr>> {
        let (pool_py, var_ids) =
            resolve_gb_ctx(py, self.pool.as_ref(), &self.var_ids, None, "RegularChain")?;
        let ids: Option<Vec<ExprId>> = {
            let pool = pool_py.borrow(py);
            self.inner
                .polys
                .iter()
                .map(|p| gbpoly_to_expr(p, &var_ids, &pool.inner))
                .collect()
        };
        ids.map(|ids| {
            ids.into_iter()
                .map(|id| PyExpr {
                    id,
                    pool: pool_py.clone_ref(py),
                })
                .collect()
        })
        .ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(
                "regular chain is over more variables than were named",
            )
        })
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "RegularChain(n_vars={}, n_polys={})",
            self.inner.n_vars,
            self.inner.len()
        )
    }
}

/// Lex-basis triangular decomposition (possibly split on factored univariates).
#[cfg(feature = "groebner")]
#[pyfunction]
#[pyo3(name = "triangularize", signature = (equations, vars))]
fn py_triangularize(
    py: Python<'_>,
    equations: Vec<PyRef<PyExpr>>,
    vars: Vec<PyRef<PyExpr>>,
) -> PyResult<Py<PyAny>> {
    same_pool!("triangularize"; equations, vars);
    if equations.is_empty() || vars.is_empty() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "triangularize requires at least one equation and one variable",
        ));
    }
    let pool_py = equations[0].pool.clone_ref(py);
    let eq_ids: Vec<ExprId> = equations.iter().map(|e| e.id).collect();
    let var_ids: Vec<ExprId> = vars.iter().map(|v| v.id).collect();

    let (result, mut side) = {
        let pool = pool_py.borrow(py);
        guard_depth_all(&pool.inner, &eq_ids)?;
        core_call(|| triangularize(eq_ids, var_ids.clone(), &pool.inner))
    };

    match result {
        Err(e) => Python::attach(|py2| {
            let exc_type = py2.get_type::<PySolverError>();
            // `triangularize` reports "this needs a splitting decomposition" as
            // `NotPolynomial` (the enum is public and exhaustive) and records the
            // real reason out of band. Recover it so the refusal raises its own
            // `E-SOLVE-004` rather than `E-SOLVE-001`, which means something else
            // entirely — a genuinely non-polynomial equation.
            if matches!(e, alkahest_core::SolverError::NotPolynomial(_)) {
                if let Some(err) = side.budget_err(py2) {
                    return Err(err);
                }
                if let Some(r) = side.triangularize.take() {
                    return Err(make_structured_err(py2, &exc_type, &r));
                }
            }
            Err(make_structured_err(py2, &exc_type, &e))
        }),
        Ok(chains) => {
            let list = pyo3::types::PyList::empty(py);
            for chain in chains {
                list.append(
                    PyRegularChain {
                        inner: chain,
                        pool: Some(pool_py.clone_ref(py)),
                        var_ids: var_ids.clone(),
                    }
                    .into_py_any(py)?,
                )?;
            }
            Ok(list.into())
        }
    }
}

// ---------------------------------------------------------------------------
// V2-1 — Modular / CRT framework
// ---------------------------------------------------------------------------

#[pyclass(name = "MultiPolyFp")]
struct PyMultiPolyFp {
    inner: MultiPolyFp,
    /// When set, carries the originating pool so variable names survive a
    /// `reduce_mod` → `lift_crt` round-trip (otherwise vars fall back to `x0`).
    pool: Option<Py<PyExprPool>>,
}

#[pymethods]
impl PyMultiPolyFp {
    /// True if this is the zero polynomial.
    #[getter]
    fn is_zero(&self) -> bool {
        self.inner.is_zero()
    }

    /// Highest total degree over all terms (`0` for the zero polynomial).
    #[getter]
    fn total_degree(&self) -> u32 {
        self.inner.total_degree()
    }

    #[getter]
    fn modulus(&self) -> u64 {
        self.inner.modulus
    }

    /// Return the polynomial's terms as a ``dict`` mapping exponent tuples
    /// to coefficients.  Exponent tuples have trailing zeros removed.
    ///
    /// Example::
    ///
    ///     fp = modular_reduce(poly, 101)
    ///     for exp_tuple, coeff in fp.terms.items():
    ///         print(exp_tuple, coeff)
    #[getter]
    fn terms<'py>(&self, py: Python<'py>) -> pyo3::Bound<'py, pyo3::types::PyDict> {
        let dict = pyo3::types::PyDict::new(py);
        for (exp, &coeff) in &self.inner.terms {
            let key = crate::pytuple(py, exp.iter().copied());
            dict.set_item(key, coeff).unwrap();
        }
        dict
    }

    fn __repr__(&self) -> String {
        format!("MultiPolyFp({})", self.inner)
    }

    fn __str__(&self) -> String {
        self.inner.to_string()
    }
}

// ---------------------------------------------------------------------------
// V3-1 — Integer number theory
// ---------------------------------------------------------------------------

/// Quadratic Dirichlet character modulo an odd square-free conductor \(q \ge 3\).
///
/// Matches the Jacobi symbol \((\\cdot \\mid q)\) on residues coprime to \(q\) (otherwise `0`).
#[pyclass(name = "DirichletChi", module = "alkahest")]
struct PyDirichletChi {
    inner: CoreQuadraticDirichlet,
}

#[pymethods]
impl PyDirichletChi {
    #[new]
    #[pyo3(text_signature = "(conductor:int)")]
    fn py_new(conductor: &Bound<'_, PyAny>) -> PyResult<Self> {
        let c = py_int_decimal(conductor)?;
        CoreQuadraticDirichlet::new(&c)
            .map(|inner| PyDirichletChi { inner })
            .map_err(number_theory_error_to_py)
    }

    #[getter]
    fn conductor(&self) -> String {
        self.inner.conductor()
    }

    fn eval(&self, n: &Bound<'_, PyAny>) -> PyResult<i32> {
        let ns = py_int_decimal(n)?;
        self.inner.eval(&ns).map_err(number_theory_error_to_py)
    }

    fn __repr__(&self) -> String {
        format!("DirichletChi({})", self.inner.conductor())
    }
}

/// Provable/prime-tested `bool` (`fmpz_is_prime`).
#[pyfunction]
#[pyo3(name = "nt_isprime", signature = (n))]
fn py_nt_isprime(n: &Bound<'_, PyAny>) -> PyResult<bool> {
    let s = py_int_decimal(n)?;
    nt_isprime(&s).map_err(number_theory_error_to_py)
}

/// Factorisation payload: `(sign, [(prime_decimal, exponent), ...])`.
#[pyfunction]
#[pyo3(name = "nt_factorint", signature = (n))]
fn py_nt_factorint(py: Python<'_>, n: &Bound<'_, PyAny>) -> PyResult<(i32, Vec<(String, u64)>)> {
    let s = py_int_decimal(n)?;
    // Budget-aware (`E-BUDGET-*` under an active budget, see
    // `factorint_bounded`), with the GIL released so `request_cancel()` from
    // another thread can reach it between factoring passes.
    py.detach(|| alkahest_core::number_theory::factorint_bounded(&s))
        .map_err(numfield::arithmetic_error_to_py)
}

/// Next prime strictly after `n` (full proof when `proved` is `True`).
#[pyfunction]
#[pyo3(name = "nt_nextprime", signature = (n, proved = true))]
fn py_nt_nextprime(n: &Bound<'_, PyAny>, proved: bool) -> PyResult<String> {
    let s = py_int_decimal(n)?;
    nt_nextprime(&s, proved).map_err(number_theory_error_to_py)
}

/// Euler φ(`n`).
#[pyfunction]
#[pyo3(name = "nt_totient", signature = (n))]
fn py_nt_totient(n: &Bound<'_, PyAny>) -> PyResult<String> {
    let s = py_int_decimal(n)?;
    nt_totient(&s).map_err(number_theory_error_to_py)
}

/// Jacobi symbol (`a`|`n`).
#[pyfunction]
#[pyo3(name = "nt_jacobi", signature = (a, n))]
fn py_nt_jacobi(a: &Bound<'_, PyAny>, n: &Bound<'_, PyAny>) -> PyResult<i32> {
    let sa = py_int_decimal(a)?;
    let sn = py_int_decimal(n)?;
    nt_jacobi_symbol(&sa, &sn).map_err(number_theory_error_to_py)
}

/// Modular `k`th root modulo prime `p` (sqrt path or inversion when `\gcd(k,p-1)=1`).
#[pyfunction]
#[pyo3(name = "nt_nthroot_mod", signature = (a, k, p))]
fn py_nt_nthroot_mod(a: &Bound<'_, PyAny>, k: u64, p: &Bound<'_, PyAny>) -> PyResult<String> {
    let sa = py_int_decimal(a)?;
    let sp = py_int_decimal(p)?;
    nt_nthroot_mod(&sa, k, &sp).map_err(number_theory_error_to_py)
}

/// Smallest nonnegative `e` with `base**e ≡ residue \pmod modulus` (`modulus` prime).
#[pyfunction]
#[pyo3(name = "nt_discrete_log", signature = (residue, base, modulus))]
fn py_nt_discrete_log(
    py: Python<'_>,
    residue: &Bound<'_, PyAny>,
    base: &Bound<'_, PyAny>,
    modulus: &Bound<'_, PyAny>,
) -> PyResult<String> {
    let sr = py_int_decimal(residue)?;
    let sb = py_int_decimal(base)?;
    let sm = py_int_decimal(modulus)?;
    // Budget-aware (`E-BUDGET-*` under an active budget), with the GIL
    // released so `request_cancel()` from another thread reaches it.
    py.detach(|| alkahest_core::number_theory::discrete_log_bounded(&sr, &sb, &sm))
        .map_err(numfield::arithmetic_error_to_py)
}

/// Reduce a polynomial over ℤ to F_p = ℤ/pℤ.
///
/// Returns a `MultiPolyFp` with coefficients in [0, p).
/// Raises `ModularError` if `p` is not prime.
#[pyfunction]
#[pyo3(name = "modular_reduce")]
fn py_modular_reduce(poly: PyRef<PyMultiPoly>, p: u64) -> PyResult<PyMultiPolyFp> {
    core_reduce_mod(poly.inner.as_multipoly(), p)
        .map(|fp| PyMultiPolyFp {
            inner: fp,
            pool: clone_opt_py(&poly.pool),
        })
        .map_err(modular_error_to_py)
}

/// Reconstruct a polynomial over ℤ from modular images via CRT.
///
/// `polys` and `primes` must have the same length.
/// All images must share the same variable list.
#[pyfunction]
#[pyo3(name = "modular_lift_crt")]
fn py_modular_lift_crt(
    polys: Vec<PyRef<PyMultiPolyFp>>,
    primes: Vec<u64>,
) -> PyResult<PyMultiPoly> {
    if polys.len() != primes.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "polys and primes must have the same length",
        ));
    }
    let images: Vec<(MultiPolyFp, u64)> = polys
        .iter()
        .zip(primes.iter())
        .map(|(p, &prime)| (p.inner.clone(), prime))
        .collect();
    // Preserve variable names from the first image's originating pool so the
    // reconstructed polynomial round-trips to the same string representation.
    let pool = polys.first().and_then(|p| clone_opt_py(&p.pool));
    core_lift_crt(&images)
        .map(|mp| PyMultiPoly {
            inner: mp.into(),
            pool,
        })
        .map_err(modular_error_to_py)
}

/// Rational reconstruction: find a/b ≡ n (mod m) with small |a| and b.
///
/// Returns `(a_str, b_str)` as decimal strings (convert with
/// `alkahest.alkahest._decimal_to_int`, which has no digit limit),
/// or `None` if no rational with norm ≤ ⌊√(m/2)⌋ exists.
/// `n_str` and `m_str` are Python ints or decimal integer strings.
#[pyfunction]
#[pyo3(name = "modular_rational_reconstruction")]
fn py_modular_rational_reconstruction(
    n_str: &Bound<'_, PyAny>,
    m_str: &Bound<'_, PyAny>,
) -> PyResult<Option<(String, String)>> {
    let n = int_or_decimal_arg(n_str, "n")?;
    let m = int_or_decimal_arg(m_str, "m")?;
    Ok(core_rational_reconstruction(&n, &m).map(|(a, b)| (a.to_string(), b.to_string())))
}

/// A Python `int` (converted by bytes) or a decimal integer string.
fn int_or_decimal_arg(ob: &Bound<'_, PyAny>, what: &str) -> PyResult<Integer> {
    if let Ok(s) = ob.cast::<pyo3::types::PyString>() {
        let s = s.to_cow()?;
        return Integer::parse(s.as_ref())
            .map(Integer::from)
            .map_err(|_| PyValueError::new_err(format!("invalid integer for {what}")));
    }
    bigint::int_from_py(ob)
        .map_err(|_| PyValueError::new_err(format!("invalid integer for {what}")))
}

/// Compute the Mignotte coefficient bound for a polynomial.
///
/// Returns the bound as a decimal integer string (use `int()` to convert).
#[pyfunction]
#[pyo3(name = "modular_mignotte_bound")]
fn py_modular_mignotte_bound(poly: PyRef<PyMultiPoly>) -> String {
    core_mignotte_bound(poly.inner.as_multipoly()).to_string()
}

/// Select the smallest lucky prime not in `used` that does not divide `avoid_divisor_str`.
///
/// `avoid_divisor_str` is a Python int or a decimal integer string. Pass `0`
/// for no constraint.
#[pyfunction]
#[pyo3(name = "modular_select_lucky_prime")]
fn py_modular_select_lucky_prime(
    avoid_divisor_str: &Bound<'_, PyAny>,
    used: Vec<u64>,
) -> PyResult<u64> {
    let avoid = int_or_decimal_arg(avoid_divisor_str, "avoid_divisor")?;
    Ok(core_select_lucky_prime(&avoid, &used))
}

/// LLL‑reduce rows of integers (same ambient dimension across rows).
#[pyfunction]
#[pyo3(name = "lat_lll_reduce_rows", signature=(rows, delta_num=None, delta_den=None))]
fn py_lat_lll_reduce_rows(
    rows: Vec<Vec<i64>>,
    delta_num: Option<i64>,
    delta_den: Option<i64>,
) -> PyResult<Vec<Vec<i64>>> {
    use rug::Integer;
    let basis: Vec<Vec<Integer>> = rows
        .into_iter()
        .map(|r| r.into_iter().map(Integer::from).collect())
        .collect();
    let reduced = match (delta_num, delta_den) {
        (Some(n), Some(d)) if d != 0 => {
            let delta = rug::Rational::from((n, d));
            core_lattice_reduce_rows_with_delta(&basis, delta).map_err(lattice_error_to_py)?
        }
        _ => core_lattice_reduce_rows(&basis).map_err(lattice_error_to_py)?,
    };
    reduced
        .into_iter()
        .map(|r| {
            r.into_iter()
                .map(|z| {
                    z.to_i64()
                        .ok_or_else(|| PyOverflowError::new_err("LLL matrix entry overflows i64"))
                })
                .collect::<PyResult<Vec<_>>>()
        })
        .collect::<PyResult<Vec<_>>>()
}

/// Search for `[aᵢ]` such that Σ aᵢ constantsᵢ ≈ 0 (mixed `float` / decimal strings).
///
/// Typical high‑precision literals: `"1.644934066848226436472415166646025189219…"` matched with
/// `precision_bits≈664` for ~200 decimals.
#[pyfunction]
#[pyo3(name = "guess_relation", signature=(constants, precision_bits=664, max_abs_coeff=None))]
fn py_guess_relation(
    py: Python<'_>,
    constants: Bound<'_, PyAny>,
    precision_bits: u32,
    max_abs_coeff: Option<u128>,
) -> PyResult<Option<Vec<Py<PyAny>>>> {
    use rug::ops::CompleteRound;
    use rug::Float;
    let precision_bits = checked_prec(precision_bits)?;
    let list = constants
        .cast::<PyList>()
        .map_err(|_| PyTypeError::new_err("constants must be a list"))?;
    let n = list.len();
    let mut xs: Vec<Float> = Vec::with_capacity(n);
    for i in 0..n {
        let item = list.get_item(i)?;
        // Python `int` is checked *before* `f64`. `extract::<f64>()` succeeds
        // for an int and rounds it: `2**60 + 1` arrived as `2**60`, and
        // `guess_relation([2**60+1, 2**60, 1])` then returned `[-1, 1, 0]`,
        // whose residual over the values actually supplied is `-1`, not `0`
        // (the true relation is `[-1, 1, 1]`). `relation_confidence` reported
        // `credible=True` with `available_digits=inf`, because `_supplied_bits`
        // treats an int as exact — which it is, right up until this line threw
        // the low bits away. Ints take the same decimal-string route as
        // strings, so the two input forms mean the same thing.
        if item.is_instance_of::<pyo3::types::PyInt>() {
            // By bytes, then one correctly-rounded conversion — the same
            // value the decimal route produced, without its digit limit.
            let z = bigint::int_from_py(&item)?;
            xs.push(Float::with_val(precision_bits, &z));
        } else if let Ok(v) = item.extract::<f64>() {
            xs.push(Float::with_val(precision_bits, v));
        } else if let Ok(s) = item.extract::<String>() {
            xs.push(
                Float::parse(s.trim())
                    .map_err(|_| {
                        pyo3::exceptions::PyValueError::new_err(
                            "could not parse decimal string as floating constant",
                        )
                    })?
                    .complete(precision_bits),
            );
        } else {
            return Err(PyTypeError::new_err(
                "each constant must be a float or decimal string",
            ));
        }
    }
    let rel = core_guess_integer_relation(&xs, precision_bits, max_abs_coeff)
        .map_err(pslq_error_to_py)?;
    Ok(match rel {
        None => None,
        Some(coeffs) => {
            // Coefficients come back as Python ints at any size. They used to be
            // narrowed to i64, and a large (usually spurious) relation escaped
            // as a raw `OverflowError: coefficient overflows i64` instead of
            // reaching the precision guard that would have judged it.
            let mut out = Vec::with_capacity(coeffs.len());
            for z in &coeffs {
                out.push(bigint::int_to_py(py, z)?);
            }
            Some(out)
        }
    })
}

// ---------------------------------------------------------------------------
// Plot — SVG polyline and Graphviz DOT renderers
// ---------------------------------------------------------------------------

#[pyfunction]
#[pyo3(name = "plot_svg", signature = (expr, var, lo, hi, width=640, height=400, n_pts=300, padding=10))]
#[allow(clippy::too_many_arguments)]
fn py_plot_svg(
    py: Python<'_>,
    expr: PyRef<PyExpr>,
    var: PyRef<PyExpr>,
    lo: f64,
    hi: f64,
    width: u32,
    height: u32,
    n_pts: usize,
    padding: u32,
) -> PyResult<String> {
    same_pool!("plot_svg"; expr, var);
    // `n_pts` reaches `Vec::with_capacity` in the renderer, so an unchecked
    // Python int is a capacity-overflow panic or an OOM kill, not an error.
    if n_pts > MAX_PLOT_POINTS {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "n_pts must be at most {MAX_PLOT_POINTS} (got {n_pts})"
        )));
    }
    let pool_ref = expr.pool.borrow(py);
    guard_depth(&pool_ref.inner, expr.id)?;
    Ok(alkahest_core::render_svg_opts(
        &pool_ref.inner,
        expr.id,
        var.id,
        lo,
        hi,
        width,
        height,
        n_pts,
        padding,
    ))
}

#[pyfunction]
#[pyo3(name = "plot_dot")]
fn py_plot_dot(py: Python<'_>, expr: PyRef<PyExpr>) -> PyResult<String> {
    let pool_ref = expr.pool.borrow(py);
    guard_depth(&pool_ref.inner, expr.id)?;
    Ok(alkahest_core::render_dot(&pool_ref.inner, expr.id))
}

// ---------------------------------------------------------------------------
// M6 — modular / p-adic evaluation of holonomic sequences
// ---------------------------------------------------------------------------

/// The result of evaluating a :class:`alkahest.ModularRecurrence`, with the
/// evidence that makes its residues trustworthy.
///
/// :attr:`singular_indices` is the field to read when a residue is surprising:
/// it lists the steps where the recurrence's leading coefficient was not a
/// unit mod ``p`` and the working precision had to absorb the loss.
#[pyclass(name = "ModularEvaluation")]
struct PyModularEvaluation {
    inner: CoreModularEvaluation,
}

#[pymethods]
impl PyModularEvaluation {
    /// The prime the evaluation ran at.
    #[getter]
    fn prime(&self) -> u64 {
        self.inner.prime()
    }

    /// ``k`` — the precision that was asked for, and delivered.
    #[getter]
    fn precision(&self) -> u32 {
        self.inner.precision()
    }

    /// ``K >= k`` — the precision the forward pass actually ran at.
    ///
    /// ``working_precision - precision`` is the total ``p``-adic precision lost
    /// to singular steps, and is ``0`` for a recurrence whose leading
    /// coefficient is a unit throughout.
    #[getter]
    fn working_precision(&self) -> u32 {
        self.inner.working_precision()
    }

    /// ``p**k``.
    #[getter]
    fn modulus(&self) -> u64 {
        self.inner.modulus()
    }

    /// How many singular steps there were, in total.
    #[getter]
    fn n_singular(&self) -> u64 {
        self.inner.n_singular()
    }

    /// How many forward steps the evaluation took.
    #[getter]
    fn steps(&self) -> u64 {
        self.inner.steps()
    }

    /// The residues, one per requested index, each in ``[0, p**k)``.
    fn residues(&self) -> Vec<u64> {
        self.inner.residues().to_vec()
    }

    /// Indices ``n`` where ``p`` divides the leading coefficient ``a_J(n)``.
    ///
    /// Truncated to the first 64; :attr:`n_singular` is the full count.
    fn singular_indices(&self) -> Vec<i64> {
        self.inner.singular_indices().to_vec()
    }

    fn __repr__(&self) -> String {
        format!(
            "ModularEvaluation(residues={:?}, prime={}, precision={}, \
             working_precision={}, n_singular={}, steps={})",
            self.inner.residues(),
            self.inner.prime(),
            self.inner.precision(),
            self.inner.working_precision(),
            self.inner.n_singular(),
            self.inner.steps()
        )
    }
}

/// Read one initial value as an exact rational ``(numerator, denominator)``.
///
/// ``int`` and :class:`fractions.Fraction` both carry ``.numerator`` /
/// ``.denominator``, so both work and nothing else does — in particular a
/// ``float`` is refused rather than converted. ``0.1`` is not one tenth, and a
/// sequence started from a binary approximation of the value you meant is a
/// different sequence, silently, because everything downstream is exact.
fn exact_rational_from_py(value: &Bound<'_, PyAny>, where_: &str) -> PyResult<(Integer, Integer)> {
    let (num, den) = match (value.getattr("numerator"), value.getattr("denominator")) {
        (Ok(n), Ok(d)) => (n, d),
        _ => {
            return Err(PyTypeError::new_err(format!(
                "{where_} must be an exact rational (int or fractions.Fraction), \
                 got {}; a float cannot be one, and evaluating a recurrence from \
                 rounded initial values evaluates a different sequence",
                value.get_type().name()?
            )))
        }
    };
    Ok((big_integer_from_py(&num)?, big_integer_from_py(&den)?))
}

fn integer_poly_from_py(value: &Bound<'_, PyAny>, where_: &str) -> PyResult<Vec<Integer>> {
    let mut out = Vec::new();
    for (i, item) in value.try_iter()?.enumerate() {
        let item = item?;
        out.push(big_integer_from_py(&item).map_err(|_| {
            PyTypeError::new_err(format!(
                "{where_}[{i}] must be an int; coefficient polynomials are over Z, \
                 so clear denominators through the whole relation first"
            ))
        })?);
    }
    Ok(out)
}

/// A P-recursive recurrence prepared for evaluation modulo prime powers.
///
/// Holds ``Σ_{i=0}^{J} a_i(n)·S(n+i) = b(n)`` with integer polynomial
/// coefficients, plus the ``J`` initial values ``S(start) … S(start+J-1)``.
/// Nothing about ``p`` is fixed at construction, so one object serves an entire
/// supercongruence sweep.
///
/// ``coeffs[i]`` is ``a_i`` written **lowest-degree coefficient first** — the
/// same convention as :attr:`alkahest.GuessedRecurrence.coeffs`, so a fitted
/// recurrence is handed straight over.
///
/// Why this is Rust and not Python: it is exact modular arithmetic in a hot
/// loop over machine words, and the `p`-adic precision accounting that makes a
/// singular index safe has to happen inside that loop. Per ``CONTRIBUTING.md``
/// § *Rust vs Python*, points 2 and 5 of the Rust column.
///
/// **The recurrence is a hypothesis about your sequence.** This class checks
/// that it is well formed and that every forward step is determined
/// ``p``-adically; it cannot check that your sequence satisfies it. Certify
/// with :func:`alkahest.zeilberger`, or fit and confirm with
/// :func:`alkahest.guess_holonomic`.
///
/// >>> import alkahest as ak
/// >>> # Apéry A005259: (n+2)³A(n+2) = (34n³+153n²+231n+117)A(n+1) − (n+1)³A(n)
/// >>> apery = ak.ModularRecurrence(
/// ...     [[1, 3, 3, 1], [-117, -231, -153, -34], [8, 12, 6, 1]],
/// ...     [1, 5],
/// ... )
/// >>> apery.value_mod(12, 13, 3)              # A(p−1) ≡ 1 (mod p³), p = 13
/// 1
/// >>> apery.value_mod(10006, 10007, 3)        # …and at p = 10007, in ~5 ms
/// 1
#[pyclass(name = "ModularRecurrence")]
struct PyModularRecurrence {
    inner: CoreModularRecurrence,
}

#[pymethods]
impl PyModularRecurrence {
    #[new]
    #[pyo3(signature = (coeffs, initial, *, rhs = None, start = 0))]
    fn new(
        coeffs: &Bound<'_, PyAny>,
        initial: &Bound<'_, PyAny>,
        rhs: Option<&Bound<'_, PyAny>>,
        start: i64,
    ) -> PyResult<Self> {
        let mut polys = Vec::new();
        for (i, item) in coeffs.try_iter()?.enumerate() {
            polys.push(integer_poly_from_py(&item?, &format!("coeffs[{i}]"))?);
        }
        let rhs = match rhs {
            Some(r) => integer_poly_from_py(r, "rhs")?,
            None => Vec::new(),
        };
        let mut inits = Vec::new();
        for (j, item) in initial.try_iter()?.enumerate() {
            inits.push(exact_rational_from_py(&item?, &format!("initial[{j}]"))?);
        }
        let inner = CoreModularRecurrence::new(polys, rhs, inits, start)
            .map_err(holonomic_modular_error_to_py)?;
        Ok(Self { inner })
    }

    /// Recurrence order ``J``; ``len(coeffs()) == order + 1``.
    #[getter]
    fn order(&self) -> usize {
        self.inner.order()
    }

    /// Largest degree of any coefficient polynomial, the right-hand side
    /// included.
    #[getter]
    fn degree(&self) -> usize {
        self.inner.degree()
    }

    /// Index ``n`` that ``initial[0]`` belongs to.
    #[getter]
    fn start(&self) -> i64 {
        self.inner.start()
    }

    /// Whether ``b(n)`` is identically zero.
    #[getter]
    fn is_homogeneous(&self) -> bool {
        self.inner.is_homogeneous()
    }

    /// ``[a_0, …, a_J]``, each a list of exact ints, lowest degree first.
    fn coeffs(&self, py: Python<'_>) -> PyResult<Vec<Vec<Py<PyAny>>>> {
        self.inner
            .coefficients()
            .iter()
            .map(|poly| integers_to_py(py, poly))
            .collect()
    }

    /// ``b(n)`` as a list of exact ints, lowest degree first; ``[]`` when
    /// homogeneous.
    fn rhs(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        integers_to_py(py, self.inner.inhomogeneity())
    }

    /// ``[S(start), …, S(start+J-1)]`` as ints or :class:`fractions.Fraction`.
    fn initial(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        self.inner
            .initial_values()
            .iter()
            .map(|(num, den)| {
                if *den == 1 {
                    bigint::int_to_py(py, num)
                } else {
                    bigint::fraction_to_py(py, num, den)
                }
            })
            .collect()
    }

    /// ``S(n) mod p**k``, computed from the recurrence without ever forming
    /// ``S(n)`` over the integers.
    ///
    /// :raises HolonomicError: ``E-HOLO-006`` when ``p**k`` is not a supported
    ///     modulus, ``E-HOLO-007`` when a step does not determine the next term
    ///     as a ``p``-adic integer, ``E-HOLO-008`` when the working precision
    ///     the singular steps demand is past the machine-word backend.
    fn value_mod(&self, n: i64, p: u64, k: u32) -> PyResult<u64> {
        self.inner
            .value_mod(n, p, k)
            .map_err(holonomic_modular_error_to_py)
    }

    /// ``[S(n) mod p**k for n in indices]``, in **one** forward pass.
    ///
    /// The indices are sorted internally and the residues come back in the
    /// order they were asked for, so evaluating a scattered set of indices
    /// costs one run to the largest of them rather than one run each.
    fn values_mod(&self, indices: Vec<i64>, p: u64, k: u32) -> PyResult<Vec<u64>> {
        let (sorted, back) = sorted_unique_with_index(&indices);
        let evaluation = self
            .inner
            .evaluate(&sorted, p, k)
            .map_err(holonomic_modular_error_to_py)?;
        Ok(back
            .iter()
            .map(|&slot| evaluation.residues()[slot])
            .collect())
    }

    /// Like :meth:`values_mod`, but returns the full
    /// :class:`alkahest.ModularEvaluation` with its precision accounting.
    fn evaluate(&self, indices: Vec<i64>, p: u64, k: u32) -> PyResult<PyModularEvaluation> {
        let (sorted, _) = sorted_unique_with_index(&indices);
        Ok(PyModularEvaluation {
            inner: self
                .inner
                .evaluate(&sorted, p, k)
                .map_err(holonomic_modular_error_to_py)?,
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "ModularRecurrence(order={}, degree={}, start={}, homogeneous={})",
            self.inner.order(),
            self.inner.degree(),
            self.inner.start(),
            self.inner.is_homogeneous()
        )
    }
}

fn integers_to_py(py: Python<'_>, values: &[Integer]) -> PyResult<Vec<Py<PyAny>>> {
    values.iter().map(|c| bigint::int_to_py(py, c)).collect()
}

/// Sort and de-duplicate, returning the sorted indices and, for each original
/// position, the slot it landed in.
fn sorted_unique_with_index(indices: &[i64]) -> (Vec<i64>, Vec<usize>) {
    let mut sorted: Vec<i64> = indices.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let back = indices
        .iter()
        .map(|n| sorted.partition_point(|s| s < n))
        .collect();
    (sorted, back)
}

/// ``binomial(a, b) mod p**k``, exactly, for ``p`` prime.
///
/// Uses the Andrew Granville / Davis–Webb factorisation of ``n!`` into its
/// ``p``-free part, which at ``k = 1`` is Lucas' theorem exactly. The cost is
/// ``O(p·k³ + log_p(a)·p·k)`` and does not grow with ``a`` beyond the
/// logarithm, so ``a`` far larger than ``p`` is the ordinary case rather than
/// the hard one.
///
/// ``b < 0`` and ``b > a`` are not errors: the binomial coefficient is ``0``.
///
/// :raises HolonomicError: ``E-HOLO-006`` when ``p`` is not prime, ``k < 1``,
///     or ``p**k >= 2**62``; ``E-HOLO-008`` when the work budget would be
///     exceeded.
///
/// >>> import alkahest as ak
/// >>> ak.binomial_mod(2 * 11 - 1, 10, 11, 3)   # Wolstenholme
/// 1
/// >>> ak.binomial_mod(1_000_000, 3, 7, 4)
/// 2261
/// >>> ak.binomial_mod(5, 9, 7, 4)
/// 0
#[pyfunction]
#[pyo3(name = "binomial_mod", signature = (a, b, p, k))]
fn py_binomial_mod(
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
    p: &Bound<'_, PyAny>,
    k: &Bound<'_, PyAny>,
) -> PyResult<u64> {
    // Out-of-range arguments are the subsystem's own typed errors (with
    // their `E-HOLO` codes), not PyO3's bare `OverflowError`: a modulus
    // `p^k` that is not a positive prime power is `E-HOLO-006` exactly as a
    // composite `p` is, and an `a`/`b` outside the supported range is a
    // malformed call, `E-HOLO-004`.
    let invalid =
        |what: String| holonomic_modular_error_to_py(CoreHolonomicModularError::InvalidInput(what));
    let modulus = |what: String| {
        holonomic_modular_error_to_py(CoreHolonomicModularError::ModulusUnsupported(what))
    };
    let a_v = int_arg::<u64>(a)?.ok_or_else(|| {
        invalid(format!(
            "binomial_mod: a = {a} must be an integer in 0 .. 2^64"
        ))
    })?;
    let b_v = int_arg::<i128>(b)?.ok_or_else(|| {
        invalid(format!(
            "binomial_mod: b = {b} is outside the supported range (|b| < 2^127)"
        ))
    })?;
    let p_v = int_arg::<u64>(p)?
        .ok_or_else(|| modulus(format!("binomial_mod: p = {p} must be a prime below 2^64")))?;
    let k_v = int_arg::<u32>(k)?
        .ok_or_else(|| modulus(format!("binomial_mod: k = {k} must be a positive integer")))?;
    core_binomial_mod(a_v, b_v, p_v, k_v).map_err(holonomic_modular_error_to_py)
}

// ===========================================================================
// Probability distributions and expectations (experimental)
// ===========================================================================

fn prob_error_to_py(e: CoreProbError) -> PyErr {
    Python::attach(|py| {
        let exc_type = py.get_type::<PyProbabilityError>();
        make_structured_err(py, &exc_type, &e)
    })
}

/// A distribution with symbolic parameters —
/// :class:`alkahest.experimental.Distribution`.
///
/// Built through the named constructors (:func:`Normal`, :func:`Gamma`, …),
/// never directly: a constructor is what checks the parameter constraints, and
/// a directly-constructible distribution could hold `sigma = -1`.
///
/// Every closed form these methods return has been **checked against numerical
/// quadrature of its own defining integral** before it was returned. One the
/// checker could not confirm raises ``E-PROB-005`` instead of arriving with a
/// caveat attached.
#[pyclass(name = "Distribution", module = "alkahest.experimental")]
struct PyDistribution {
    inner: CoreDistribution,
    pool: Py<PyExprPool>,
}

fn dist_kind_name(k: CoreDistKind) -> &'static str {
    k.name()
}

#[pymethods]
impl PyDistribution {
    fn __repr__(&self, py: Python<'_>) -> String {
        let pool = self.pool.borrow(py);
        let args: Vec<String> = self
            .inner
            .params()
            .iter()
            .map(|&p| pool.inner.display(p).to_string())
            .collect();
        format!("{}({})", dist_kind_name(self.inner.kind()), args.join(", "))
    }

    /// The distribution's name, e.g. ``"Normal"``.
    #[getter]
    fn kind(&self) -> &'static str {
        dist_kind_name(self.inner.kind())
    }

    /// The parameters, in constructor order.
    fn params(&self, py: Python<'_>) -> Vec<PyExpr> {
        self.inner
            .params()
            .iter()
            .map(|&id| PyExpr {
                id,
                pool: self.pool.clone_ref(py),
            })
            .collect()
    }

    /// Where the mass lives, as a string tag plus the endpoints where it has
    /// them: ``("real", None)``, ``("positive", None)``,
    /// ``("interval", (lo, hi))``, ``("integers_up_to", n)``,
    /// ``("non_negative_integers", None)``.
    fn support(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let pool = self.pool.borrow(py);
        let out = match self.inner.support(&pool.inner) {
            CoreSupport::Real => ("real", py.None()),
            CoreSupport::Positive => ("positive", py.None()),
            CoreSupport::Interval(lo, hi) => (
                "interval",
                (
                    PyExpr {
                        id: lo,
                        pool: self.pool.clone_ref(py),
                    },
                    PyExpr {
                        id: hi,
                        pool: self.pool.clone_ref(py),
                    },
                )
                    .into_py_any(py)?,
            ),
            CoreSupport::IntegersUpTo(n) => ("integers_up_to", n.into_py_any(py)?),
            CoreSupport::NonNegativeIntegers => ("non_negative_integers", py.None()),
            // A `Binomial` whose `n` is symbolic: the same tag, with the
            // endpoint as an `Expr` instead of an `int`.
            CoreSupport::IntegersUpToSymbolic(n) => (
                "integers_up_to",
                PyExpr {
                    id: n,
                    pool: self.pool.clone_ref(py),
                }
                .into_py_any(py)?,
            ),
            _ => ("unknown", py.None()),
        };
        out.into_py_any(py)
    }

    /// The parameter constraints, as predicate expressions.
    ///
    /// A constraint over *numeric* parameters was already checked by the
    /// constructor and appears here as a record. One over a **symbolic**
    /// parameter has not been decided by anybody and is the caller's to
    /// discharge — which is why this returns predicates rather than a bool.
    fn constraints(&self, py: Python<'_>) -> Vec<PyExpr> {
        let pool = self.pool.borrow(py);
        self.inner
            .constraints(&pool.inner)
            .into_iter()
            .map(|id| PyExpr {
                id,
                pool: self.pool.clone_ref(py),
            })
            .collect()
    }

    /// The density at ``x`` (continuous) or the mass at ``k`` (discrete),
    /// **on the support only** — it is not extended by zero outside it.
    fn pdf(&self, py: Python<'_>, x: PyRef<PyExpr>) -> PyResult<PyExpr> {
        same_pool!("Distribution.pdf"; self.pool, x);
        let pool = self.pool.borrow(py);
        guard_depth(&pool.inner, x.id)?;
        let id = self.inner.pdf(x.id, &pool.inner);
        Ok(PyExpr {
            id,
            pool: self.pool.clone_ref(py),
        })
    }

    /// ``E[X]``, verified.
    fn mean(&self, py: Python<'_>) -> PyResult<PyExpr> {
        self.derived(py, |d, pool| d.mean(pool))
    }

    /// ``Var[X]``, verified against ``∫(x - E[X])²p(x)dx``.
    fn variance(&self, py: Python<'_>) -> PyResult<PyExpr> {
        self.derived(py, |d, pool| d.variance(pool))
    }

    /// The raw moment ``E[Xⁿ]``, verified.
    fn moment(&self, py: Python<'_>, n: u32) -> PyResult<PyExpr> {
        self.derived(py, |d, pool| d.moment(n, pool))
    }

    /// ``P(X ≤ x)``, verified against the density it accumulates.
    ///
    /// Raises ``E-PROB-004`` where the CDF needs a special function this
    /// library does not have — a non-integer ``Gamma`` shape (incomplete
    /// gamma), non-integer ``Beta`` parameters (incomplete beta), or any
    /// discrete law.
    fn cdf(&self, py: Python<'_>, x: PyRef<PyExpr>) -> PyResult<PyExpr> {
        same_pool!("Distribution.cdf"; self.pool, x);
        let id = x.id;
        self.guard_arg(py, id)?;
        self.derived(py, move |d, pool| d.cdf(id, pool))
    }

    /// ``F⁻¹(p)``, verified by pushing it back through the density.
    ///
    /// Only ``Uniform`` and ``Exponential`` close; everything else raises
    /// ``E-PROB-004`` (the normal quantile needs ``erf⁻¹``).
    fn quantile(&self, py: Python<'_>, p: PyRef<PyExpr>) -> PyResult<PyExpr> {
        same_pool!("Distribution.quantile"; self.pool, p);
        let id = p.id;
        self.guard_arg(py, id)?;
        self.derived(py, move |d, pool| d.quantile(id, pool))
    }

    /// The characteristic function ``φ_X(t) = E[e^{itX}]``, verified against
    /// the defining integral and — where the transform has a rule for the
    /// density — against ``fourier_transform`` at ``-t/2π``.
    ///
    /// Complex-valued: evaluate it with ``evaluate(..., mode="complex")``, not
    /// the real evaluator.
    ///
    /// Raises ``E-PROB-004`` for ``LogNormal`` (whose ``φ`` has no closed form
    /// at all) and ``Beta`` (which needs ``₁F₁``).
    ///
    /// There is **no inversion** here: recovering a density or a price from
    /// ``φ`` is an oscillatory contour integral, and
    /// ``inverse_fourier_transform`` is a rule table rather than a contour
    /// integrator.
    fn characteristic_function(&self, py: Python<'_>, t: PyRef<PyExpr>) -> PyResult<PyExpr> {
        same_pool!("Distribution.characteristic_function"; self.pool, t);
        let id = t.id;
        self.guard_arg(py, id)?;
        self.derived(py, move |d, pool| core_characteristic_function(d, id, pool))
    }

    /// The entropy, in nats unless ``base`` says otherwise, verified against
    /// its own defining integral.
    ///
    /// **Two different quantities share this name.** On a discrete support
    /// this is the Shannon entropy ``H = -sum p log p``: non-negative, zero at
    /// a point mass, unchanged by relabelling the atoms. On a continuous
    /// support it is the *differential* entropy ``h = -int f log f``, and
    /// almost none of that carries over:
    ///
    /// - ``h`` is **not non-negative**. ``Uniform(0, 1/2).entropy()`` is
    ///   ``log(1/2) = -0.693``, and that negative number is the answer — it is
    ///   not clamped, and it is not "the information content" of anything.
    ///   ``Uniform(0, b)`` with a symbolic ``b`` gives ``log(b)``, of either
    ///   sign, because neither sign is decidable.
    /// - ``h`` is **not invariant under a change of variables**; it shifts by
    ///   ``E[log|dx/dy|]``. ``LogNormal(mu, sigma)`` is ``exp`` of a
    ///   ``Normal(mu, sigma)`` and its entropy is larger by exactly ``mu``.
    /// - ``h`` is **not the limit of** ``H``. Quantising at width ``d`` gives
    ///   ``H ~ h - log d``, which diverges.
    ///
    /// ``base=None`` (the default) is nats; pass ``2`` for bits. A numeric
    /// base that is ``<= 0`` or ``1`` raises ``E-PROB-001``.
    ///
    /// Raises ``E-PROB-004`` for ``Poisson``: its entropy is
    /// ``lam(1 - log lam)`` plus ``e^{-lam} sum lam^k log(k!)/k!``, and that
    /// residual sum is not an elementary or standard special function.
    #[pyo3(signature = (base=None))]
    fn entropy(&self, py: Python<'_>, base: Option<PyRef<PyExpr>>) -> PyResult<PyExpr> {
        same_pool!("Distribution.entropy"; self.pool, base);
        if let Some(b) = &base {
            if !b.pool.is(&self.pool) {
                return Err(pool_mismatch_err());
            }
        }
        let b = base.map(|e| e.id);
        if let Some(id) = b {
            self.guard_arg(py, id)?;
        }
        self.derived(py, move |d, pool| d.entropy(b, pool))
    }

    /// The moment generating function ``M_X(t) = E[e^{tX}]``, verified against
    /// its defining integral, **with its region of convergence reported rather
    /// than assumed**.
    ///
    /// This is where a table lookup and a correct answer part company.
    /// ``M_X(t) = lambda/(lambda - t)`` for an ``Exponential(lambda)`` holds
    /// only on ``t < lambda``; outside that strip the same expression is
    /// finite, clean, and the value of no integral. So:
    ///
    /// * a ``t`` that can be **decided** to sit outside the strip raises
    ///   ``E-PROB-006`` — the quantity is ``+inf``, not a rational function;
    /// * a ``t`` that cannot be decided returns the closed form with
    ///   ``lambda - t > 0`` on :func:`prob_side_conditions`;
    /// * a law whose MGF is entire records that in the derivation log and
    ///   leaves the condition list empty — so empty means *checked*, not
    ///   *not looked at*.
    ///
    /// Raises ``E-PROB-006`` for ``LogNormal`` at a positive or undecidable
    /// ``t``: ``E[e^{tX}]`` diverges for **every** ``t > 0``, and completing
    /// the square anyway is the archetypal silent error this module exists to
    /// prevent. A ``t`` decidably ``<= 0`` raises ``E-PROB-004`` instead —
    /// there the expectation is finite and what is missing is a closed form.
    /// ``Beta`` raises ``E-PROB-004``: its MGF is ``1F1(a; a+b; t)``.
    fn moment_generating_function(&self, py: Python<'_>, t: PyRef<PyExpr>) -> PyResult<PyExpr> {
        same_pool!("Distribution.moment_generating_function"; self.pool, t);
        let id = t.id;
        self.guard_arg(py, id)?;
        self.derived(py, move |d, pool| d.moment_generating_function(id, pool))
    }

    /// The cumulant generating function ``K_X(t) = log M_X(t)``, verified as
    /// ``exp(K(t)) == E[e^{tX}]`` — so the logarithm is exercised rather than
    /// cancelled.
    ///
    /// Carries the same convergence strip as
    /// :meth:`moment_generating_function`, through the same channel: the
    /// logarithm of a divergent expectation is not a cumulant generating
    /// function. ``Beta`` raises ``E-PROB-004`` here while :meth:`cumulant`
    /// does not — ``K`` is analytic at the origin for a Beta, it simply has no
    /// name in this library.
    fn cumulant_generating_function(&self, py: Python<'_>, t: PyRef<PyExpr>) -> PyResult<PyExpr> {
        same_pool!("Distribution.cumulant_generating_function"; self.pool, t);
        let id = t.id;
        self.guard_arg(py, id)?;
        self.derived(py, move |d, pool| d.cumulant_generating_function(id, pool))
    }

    /// The probability generating function ``G_X(z) = E[z**X]``, verified
    /// against ``sum_k z**k P(X = k)``.
    ///
    /// Defined only for a law supported on the non-negative integers —
    /// ``Bernoulli``, ``Binomial``, ``Poisson``. Everything else raises
    /// ``E-PROB-002`` naming its support. ``E[z**X]`` for a ``Normal`` is a
    /// category error rather than a harder integral: the formal rewrite
    /// ``E[exp(X log z)]`` returns a clean number, that number is the *moment*
    /// generating function at ``log z``, and it says nothing about any
    /// ``P(X = k)`` — all of which are zero.
    ///
    /// All three integer laws here converge for every ``z``: two because
    /// ``G`` is a polynomial, the Poisson because ``G`` is entire. The
    /// derivation log says which.
    fn probability_generating_function(
        &self,
        py: Python<'_>,
        z: PyRef<PyExpr>,
    ) -> PyResult<PyExpr> {
        same_pool!("Distribution.probability_generating_function"; self.pool, z);
        let id = z.id;
        self.guard_arg(py, id)?;
        self.derived(py, move |d, pool| {
            d.probability_generating_function(id, pool)
        })
    }

    /// The factorial moment ``E[X(X-1)...(X-n+1)]``, which is ``G_X**(n)(1)``,
    /// verified against the defining sum.
    ///
    /// Raises ``E-PROB-002`` for a continuous law — there is no ``G`` to
    /// differentiate — and for ``n`` past ``MAX_MOMENT_ORDER``.
    fn factorial_moment(&self, py: Python<'_>, n: u32) -> PyResult<PyExpr> {
        self.derived(py, move |d, pool| d.factorial_moment(n, pool))
    }

    /// The ``n``-th cumulant ``kappa_n = K_X**(n)(0)``, verified.
    ///
    /// ``kappa_1`` is the mean and ``kappa_2`` the variance; for a ``Normal``
    /// every ``kappa_n`` with ``n >= 3`` is exactly ``0``, and for a
    /// ``Poisson(lam)`` every ``kappa_n`` is ``lam``.
    ///
    /// The claim comes from the moment-cumulant recursion over the raw-moment
    /// table and is checked against the expression of ``kappa_n`` in the
    /// **central** moments, each quadratured from its own defining integral —
    /// a different identity on different data, because re-running the same
    /// recursion over quadratured raw moments would agree with a wrong
    /// recursion.
    ///
    /// Raises ``E-PROB-006`` for ``LogNormal``, whose ``K`` exists on no
    /// neighbourhood of the origin: the recursion runs perfectly well and what
    /// it computes is the coefficient of a divergent series. Use
    /// :meth:`skewness` and :meth:`excess_kurtosis`, which are defined from
    /// central moments and do exist there. Raises ``E-PROB-002`` for ``n = 0``
    /// and for ``n`` past ``MAX_CUMULANT_ORDER`` (6).
    fn cumulant(&self, py: Python<'_>, n: u32) -> PyResult<PyExpr> {
        self.derived(py, move |d, pool| d.cumulant(n, pool))
    }

    /// ``gamma_1 = E[((X - mu)/sigma)**3] = kappa_3/sigma**3``, verified
    /// against that expectation.
    ///
    /// Built from central moments rather than from :meth:`cumulant`, and the
    /// difference is not cosmetic: a ``LogNormal`` has no cumulants and does
    /// have the skewness ``(exp(s**2) + 2)*sqrt(exp(s**2) - 1)`` that every
    /// reference prints.
    fn skewness(&self, py: Python<'_>) -> PyResult<PyExpr> {
        self.derived(py, |d, pool| d.skewness(pool))
    }

    /// ``gamma_2 = E[((X - mu)/sigma)**4] - 3 = kappa_4/sigma**4``, verified.
    ///
    /// **Excess** kurtosis: ``0`` for a normal, not ``3``. The two conventions
    /// differ by exactly the constant a reader is least likely to notice, so
    /// the one returned is the one whose name says which it is.
    fn excess_kurtosis(&self, py: Python<'_>) -> PyResult<PyExpr> {
        self.derived(py, |d, pool| d.excess_kurtosis(pool))
    }
}

impl PyDistribution {
    /// Refuse an argument too deeply nested for the recursive routes below.
    /// Also starts the call's prob channel (see [`reset_prob_side_conditions`]).
    fn guard_arg(&self, py: Python<'_>, id: ExprId) -> PyResult<()> {
        reset_prob_side_conditions();
        guard_depth(&self.pool.borrow(py).inner, id)
    }

    fn derived<F>(&self, py: Python<'_>, f: F) -> PyResult<PyExpr>
    where
        F: FnOnce(
            &CoreDistribution,
            &alkahest_core::ExprPool,
        ) -> Result<alkahest_core::deriv::DerivedExpr<ExprId>, CoreProbError>,
    {
        let pool_ref = self.pool.borrow(py);
        let out = f(&self.inner, &pool_ref.inner);
        // Drained whether the call succeeded or failed, so
        // `prob_side_conditions()` always describes *this* call. `mean`,
        // `moment` and the rest record nothing and therefore clear it, which is
        // the point: a stale hypothesis read as a fresh one is worse than none.
        capture_prob_side_conditions(&pool_ref.inner);
        let out = out.map_err(prob_error_to_py)?;
        Ok(PyExpr {
            id: out.value,
            pool: self.pool.clone_ref(py),
        })
    }
}

fn build_dist(
    py: Python<'_>,
    pool: Py<PyExprPool>,
    params: &[ExprId],
    make: impl FnOnce(&alkahest_core::ExprPool) -> Result<CoreDistribution, CoreProbError>,
) -> PyResult<PyDistribution> {
    let inner = {
        let pool_ref = pool.borrow(py);
        // Parameter validation walks each parameter (is it a positive
        // constant? a probability?), recursively.
        guard_depth_all(&pool_ref.inner, params)?;
        make(&pool_ref.inner).map_err(prob_error_to_py)?
    };
    Ok(PyDistribution { inner, pool })
}

/// ``Normal(mu, sigma)`` — requires ``sigma > 0``.
///
/// A numeric ``sigma <= 0`` raises ``E-PROB-001``; a symbolic one is accepted
/// and travels on :meth:`Distribution.constraints`.
#[pyfunction]
#[pyo3(name = "Normal")]
fn py_dist_normal(
    py: Python<'_>,
    mu: PyRef<PyExpr>,
    sigma: PyRef<PyExpr>,
) -> PyResult<PyDistribution> {
    same_pool!("Normal"; mu, sigma);
    let (a, b) = (mu.id, sigma.id);
    build_dist(py, mu.pool.clone_ref(py), &[a, b], |p| {
        CoreDistribution::normal(a, b, p)
    })
}

/// ``LogNormal(mu, sigma)`` — ``log X ~ Normal(mu, sigma)``.
///
/// Note the convention: ``mu`` and ``sigma`` parametrise the *underlying
/// normal*, so ``E[X] = exp(mu + sigma**2/2)``, not ``mu``.
#[pyfunction]
#[pyo3(name = "LogNormal")]
fn py_dist_log_normal(
    py: Python<'_>,
    mu: PyRef<PyExpr>,
    sigma: PyRef<PyExpr>,
) -> PyResult<PyDistribution> {
    same_pool!("LogNormal"; mu, sigma);
    let (a, b) = (mu.id, sigma.id);
    build_dist(py, mu.pool.clone_ref(py), &[a, b], |p| {
        CoreDistribution::log_normal(a, b, p)
    })
}

/// ``Uniform(a, b)`` — requires ``a < b``.
#[pyfunction]
#[pyo3(name = "Uniform")]
fn py_dist_uniform(py: Python<'_>, a: PyRef<PyExpr>, b: PyRef<PyExpr>) -> PyResult<PyDistribution> {
    same_pool!("Uniform"; a, b);
    let (x, y) = (a.id, b.id);
    build_dist(py, a.pool.clone_ref(py), &[x, y], |p| {
        CoreDistribution::uniform(x, y, p)
    })
}

/// ``Exponential(lam)`` — rate parametrisation, mean ``1/lam``.
#[pyfunction]
#[pyo3(name = "Exponential")]
fn py_dist_exponential(py: Python<'_>, lam: PyRef<PyExpr>) -> PyResult<PyDistribution> {
    let a = lam.id;
    build_dist(py, lam.pool.clone_ref(py), &[a], |p| {
        CoreDistribution::exponential(a, p)
    })
}

/// ``Gamma(k, theta)`` — **shape–scale**, mean ``k*theta``.
///
/// The other common convention is shape–*rate*; pass ``1/rate`` as ``theta``.
#[pyfunction]
#[pyo3(name = "Gamma")]
fn py_dist_gamma(
    py: Python<'_>,
    k: PyRef<PyExpr>,
    theta: PyRef<PyExpr>,
) -> PyResult<PyDistribution> {
    same_pool!("Gamma"; k, theta);
    let (a, b) = (k.id, theta.id);
    build_dist(py, k.pool.clone_ref(py), &[a, b], |p| {
        CoreDistribution::gamma(a, b, p)
    })
}

/// ``Beta(alpha, beta)`` on ``[0, 1]``.
#[pyfunction]
#[pyo3(name = "Beta")]
fn py_dist_beta(
    py: Python<'_>,
    alpha: PyRef<PyExpr>,
    beta: PyRef<PyExpr>,
) -> PyResult<PyDistribution> {
    same_pool!("Beta"; alpha, beta);
    let (a, b) = (alpha.id, beta.id);
    build_dist(py, alpha.pool.clone_ref(py), &[a, b], |p| {
        CoreDistribution::beta(a, b, p)
    })
}

/// ``Bernoulli(p)`` on ``{0, 1}``.
#[pyfunction]
#[pyo3(name = "Bernoulli")]
fn py_dist_bernoulli(py: Python<'_>, prob: PyRef<PyExpr>) -> PyResult<PyDistribution> {
    let a = prob.id;
    build_dist(py, prob.pool.clone_ref(py), &[a], |p| {
        CoreDistribution::bernoulli(a, p)
    })
}

/// ``Binomial(n, p)`` on ``{0…n}``.
///
/// ``n`` is a non-negative integer literal **or a symbolic expression**. A
/// symbolic ``n`` carries ``n >= 0`` on :meth:`Distribution.constraints` and
/// ``n`` integer on :func:`prob_side_conditions`; moments, generating
/// functions, cumulants, skewness and kurtosis come from closed forms in ``n``
/// (``n*p``, ``n*p*(1-p)``, ``(1-p+p*exp(t))**n``) checked against the finite
/// defining sum at integer ``n``. Routes that must enumerate ``{0…n}`` — the
/// CDF, the entropy, a non-polynomial :func:`expectation` — refuse it. A
/// numeric ``n`` that is not a non-negative integer raises ``E-PROB-001``.
#[pyfunction]
#[pyo3(name = "Binomial")]
fn py_dist_binomial(
    py: Python<'_>,
    n: PyRef<PyExpr>,
    prob: PyRef<PyExpr>,
) -> PyResult<PyDistribution> {
    same_pool!("Binomial"; n, prob);
    let (a, b) = (n.id, prob.id);
    build_dist(py, n.pool.clone_ref(py), &[a, b], |p| {
        CoreDistribution::binomial(a, b, p)
    })
}

/// ``Poisson(lam)`` on ``{0, 1, 2, …}``.
#[pyfunction]
#[pyo3(name = "Poisson")]
fn py_dist_poisson(py: Python<'_>, lam: PyRef<PyExpr>) -> PyResult<PyDistribution> {
    let a = lam.id;
    build_dist(py, lam.pool.clone_ref(py), &[a], |p| {
        CoreDistribution::poisson(a, p)
    })
}

std::thread_local! {
    static PROB_SIDE_CONDITIONS: std::cell::RefCell<Vec<String>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Drain the core channel and render it, so [`py_prob_side_conditions`]
/// describes *this* call whether it succeeded or failed.
/// Empty the rendered prob channel at the start of a call whose arguments can
/// be refused before the core runs (an over-deep argument, a pool mismatch, a
/// malformed block list), so the refusal leaves no earlier call's hypotheses
/// readable as its own. The core call itself is drained by
/// [`capture_prob_side_conditions`] on both of its paths.
pub(crate) fn reset_prob_side_conditions() {
    PROB_SIDE_CONDITIONS.with(|c| c.borrow_mut().clear());
}

fn capture_prob_side_conditions(pool: &alkahest_core::ExprPool) {
    let rendered: Vec<String> = core_take_prob_side_conditions()
        .iter()
        .map(|c| render_side_condition_or_depth(pool, c))
        .collect();
    PROB_SIDE_CONDITIONS.with(|c| *c.borrow_mut() = rendered);
}

/// `experimental.prob_side_conditions() -> list[str]`
///
/// The hypotheses the most recent :class:`Distribution` method or
/// :func:`expectation` call **on this thread** had to assume in order to
/// return the answer it did — one rendered string per condition, e.g.
/// ``"x > 0"``.
///
/// The returned value is an ``Expr``, so there is nowhere in band to hang a
/// hypothesis. Without this channel a conditional answer and a theorem are
/// indistinguishable at the call site, which is the failure this library
/// exists to avoid. Read it immediately after the call::
///
///     F = Gamma(3, Fraction(4, 5)).cdf(x)      # symbolic x
///     assert prob_side_conditions() == ["x > 0"]
///
/// Non-empty in exactly the cases the argument could not be *placed*:
///
/// - ``cdf(x)`` for a symbolic ``x``. The closed forms are the in-support
///   branch; ``P(X <= x)`` is ``0`` below the support and ``1`` above it, and
///   the formula does not fail there — ``Gamma(3, 4/5)`` at ``x = -5`` is
///   ``-7396.87``, offered as a probability. A ``x`` that *can* be placed is
///   answered exactly and records nothing, and a ``Normal`` — whose support is
///   the whole line — never records anything at all.
/// - ``quantile(p)`` for a symbolic ``p``: ``F**-1`` is defined on ``[0, 1]``
///   and off it the closed forms return a number rather than failing.
/// - ``expectation`` of a payoff whose kink cannot be placed inside the
///   support: ``E[max(S - K, 0)]`` with a symbolic strike needs ``K > 0``.
///
/// Reset by every one of those entry points, including on the refusal path, so
/// a stale list is never attributed to a call that failed. An empty list means
/// every branch taken was forced by the input, not that none was taken.
/// Repeated reads of the same call agree.
#[pyfunction]
#[pyo3(name = "prob_side_conditions")]
fn py_prob_side_conditions() -> Vec<String> {
    PROB_SIDE_CONDITIONS.with(|c| c.borrow().clone())
}

/// ``expectation(f, var, dist)`` — ``E[f(X)]`` where ``f`` is written in
/// ``var``.
///
/// The answer is checked against quadrature of ``f(x)·p(x)`` over the support
/// before it is returned. Raises ``E-PROB-006`` when that integral **diverges**
/// (checked *before* the symbolic work, so the answer is "no value exists"
/// rather than "the integrator declined"), ``E-PROB-003`` naming the integral
/// the integrator could not close, and ``E-PROB-005`` if the assembled closed
/// form did not survive the gate.
///
/// ``max(x - K, 0)`` is handled: the support is cut at the kink and each side
/// carries its own linear piece, which is what makes
/// ``expectation(max(S - K, 0), S, LogNormal(mu, sigma))`` come out as
/// Black–Scholes.
#[pyfunction]
#[pyo3(name = "expectation")]
fn py_expectation(
    py: Python<'_>,
    f: PyRef<PyExpr>,
    var: PyRef<PyExpr>,
    dist: PyRef<PyDistribution>,
) -> PyResult<PyExpr> {
    reset_prob_side_conditions();
    same_pool!("expectation"; f, var, dist);
    let pool_py = f.pool.clone_ref(py);
    let (fid, vid) = (f.id, var.id);
    let out = {
        let pool_ref = pool_py.borrow(py);
        guard_depth_all(&pool_ref.inner, &[f.id, var.id])?;
        let out = core_expectation(fid, vid, &dist.inner, &pool_ref.inner);
        // Drained on both paths: a refusal must clear the channel, not leave
        // the previous call's hypotheses readable as this one's.
        capture_prob_side_conditions(&pool_ref.inner);
        out.map_err(prob_error_to_py)?
    };
    Ok(PyExpr {
        id: out.value,
        pool: pool_py,
    })
}

fn affine_args(
    py: Python<'_>,
    variates: Vec<(PyExpr, Py<PyDistribution>)>,
) -> PyResult<Vec<(ExprId, CoreDistribution)>> {
    variates
        .into_iter()
        .map(|(v, d)| {
            let d = d.borrow(py);
            Ok((v.id, d.inner.clone()))
        })
        .collect()
}

/// ``expectation_affine(expr, [(var, dist), …])`` —
/// ``E[Σ aᵢXᵢ + c] = Σ aᵢE[Xᵢ] + c``.
///
/// Linearity of expectation holds for **any** joint law, dependent or not,
/// which is exactly why this is the combination rule offered and covariance is
/// not. A product of two variates raises ``E-PROB-002``: its expectation
/// depends on a joint law this module does not model, and guessing at one is
/// how a wrong covariance gets returned silently.
#[pyfunction]
#[pyo3(name = "expectation_affine")]
fn py_expectation_affine(
    py: Python<'_>,
    expr: PyRef<PyExpr>,
    variates: Vec<(PyExpr, Py<PyDistribution>)>,
) -> PyResult<PyExpr> {
    same_pool!("expectation_affine"; expr, variates);
    let pool_py = expr.pool.clone_ref(py);
    let eid = expr.id;
    let args = affine_args(py, variates)?;
    let out = {
        let pool_ref = pool_py.borrow(py);
        guard_depth_all(&pool_ref.inner, &[expr.id])?;
        core_expectation_affine(eid, &args, &pool_ref.inner).map_err(prob_error_to_py)?
    };
    Ok(PyExpr {
        id: out.value,
        pool: pool_py,
    })
}

/// ``variance_affine_independent(expr, [(var, dist), …])`` —
/// ``Var[Σ aᵢXᵢ + c] = Σ aᵢ²Var[Xᵢ]``, **assuming independence**.
///
/// The assumption is in the name because nothing can check it: a list of
/// marginal distributions does not record whether they are independent, and
/// under dependence the answer is short by ``2Σ_{i<j}aᵢaⱼCov(Xᵢ,Xⱼ)`` with no
/// indication that anything is missing. If you cannot assert independence, do
/// not call this.
#[pyfunction]
#[pyo3(name = "variance_affine_independent")]
fn py_variance_affine_independent(
    py: Python<'_>,
    expr: PyRef<PyExpr>,
    variates: Vec<(PyExpr, Py<PyDistribution>)>,
) -> PyResult<PyExpr> {
    same_pool!("variance_affine_independent"; expr, variates);
    let pool_py = expr.pool.clone_ref(py);
    let eid = expr.id;
    let args = affine_args(py, variates)?;
    let out = {
        let pool_ref = pool_py.borrow(py);
        guard_depth_all(&pool_ref.inner, &[expr.id])?;
        core_variance_affine_independent(eid, &args, &pool_ref.inner).map_err(prob_error_to_py)?
    };
    Ok(PyExpr {
        id: out.value,
        pool: pool_py,
    })
}

// ---------------------------------------------------------------------------
// Vector calculus and quaternions (experimental surface)
// ---------------------------------------------------------------------------

pyo3::create_exception!(alkahest, PyVectorError, PyAlkahestError);
pyo3::create_exception!(alkahest, PyQuaternionError, PyAlkahestError);

fn vector_error_to_py(e: alkahest_core::vector::VectorError) -> PyErr {
    Python::attach(|py| {
        let exc_type = py.get_type::<PyVectorError>();
        make_structured_err(py, &exc_type, &e)
    })
}

fn quaternion_error_to_py(e: alkahest_core::algebra::quaternion::QuaternionError) -> PyErr {
    Python::attach(|py| {
        let exc_type = py.get_type::<PyQuaternionError>();
        make_structured_err(py, &exc_type, &e)
    })
}

/// The pool behind the first `Expr`/`DerivedResult` in `items`, if any.
///
/// Same rule `Matrix.from_rows` uses: bare numbers are coerced into the pool
/// the symbolic entries already live in, and an all-numeric argument list has
/// no pool to infer.
fn pool_from_items(py: Python<'_>, items: &[Bound<'_, PyAny>]) -> Option<Py<PyExprPool>> {
    for item in items {
        if let Ok(e) = item.extract::<PyRef<PyExpr>>() {
            return Some(e.pool.clone_ref(py));
        }
        if let Ok(dr) = item.cast::<PyDerivedResult>() {
            return Some(dr.borrow().value.pool.clone_ref(py));
        }
    }
    None
}

fn require_three(items: &[Bound<'_, PyAny>], what: &str) -> PyResult<()> {
    if items.len() != 3 {
        return Err(PyTypeError::new_err(format!(
            "{what} takes exactly 3 components, got {}",
            items.len()
        )));
    }
    Ok(())
}

fn coerce_vec3(
    pool_py: &Py<PyExprPool>,
    items: &[Bound<'_, PyAny>],
    py: Python<'_>,
    what: &str,
) -> PyResult<[ExprId; 3]> {
    require_three(items, what)?;
    Ok([
        coerce_substituent(pool_py, &items[0], py)?,
        coerce_substituent(pool_py, &items[1], py)?,
        coerce_substituent(pool_py, &items[2], py)?,
    ])
}

fn vec3_to_py(v: [ExprId; 3], pool_py: &Py<PyExprPool>, py: Python<'_>) -> Py<PyAny> {
    crate::pytuple(
        py,
        v.iter().map(|&id| {
            PyExpr {
                id,
                pool: pool_py.clone_ref(py),
            }
            .to_py_any(py)
        }),
    )
    .to_py_any(py)
}

/// An orthogonal coordinate system — three coordinate symbols and their scale
/// factors.
///
/// Build one with :meth:`cartesian`, :meth:`cylindrical`, :meth:`spherical` or
/// :meth:`from_embedding`. There is no constructor taking scale factors
/// directly: the three built-in charts carry textbook values, and anything
/// else has to come from an embedding whose orthogonality was *checked*
/// (``E-VEC-004`` when it cannot be).
///
/// Vector fields are given in **physical** components — the local orthonormal
/// frame — which is the convention ``sympy.vector`` uses and the one an
/// engineer means by "the ρ component".
#[pyclass(from_py_object, name = "Coordinates", module = "alkahest.experimental")]
struct PyCoordinates {
    inner: alkahest_core::vector::Coordinates,
    pool: Py<PyExprPool>,
}

impl Clone for PyCoordinates {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            pool: clone_py(&self.pool),
        }
    }
}

#[pymethods]
impl PyCoordinates {
    /// Cartesian ``(x, y, z)`` — scale factors ``(1, 1, 1)``.
    #[staticmethod]
    fn cartesian(
        py: Python<'_>,
        x: PyRef<PyExpr>,
        y: PyRef<PyExpr>,
        z: PyRef<PyExpr>,
    ) -> PyResult<PyCoordinates> {
        same_pool!("Coordinates.cartesian"; x, y, z);
        let pool_py = x.pool.clone_ref(py);
        if !y.pool.is(&pool_py) || !z.pool.is(&pool_py) {
            return Err(pool_mismatch_err());
        }
        let inner = {
            let pool = pool_py.borrow(py);
            alkahest_core::vector::Coordinates::cartesian(x.id, y.id, z.id, &pool.inner)
                .map_err(vector_error_to_py)?
        };
        Ok(PyCoordinates {
            inner,
            pool: pool_py,
        })
    }

    /// Cylindrical ``(ρ, φ, z)`` — scale factors ``(1, ρ, 1)``, with
    /// ``x = ρ cos φ``, ``y = ρ sin φ``. Right-handed in this order.
    #[staticmethod]
    fn cylindrical(
        py: Python<'_>,
        rho: PyRef<PyExpr>,
        phi: PyRef<PyExpr>,
        z: PyRef<PyExpr>,
    ) -> PyResult<PyCoordinates> {
        same_pool!("Coordinates.cylindrical"; rho, phi, z);
        let pool_py = rho.pool.clone_ref(py);
        if !phi.pool.is(&pool_py) || !z.pool.is(&pool_py) {
            return Err(pool_mismatch_err());
        }
        let inner = {
            let pool = pool_py.borrow(py);
            alkahest_core::vector::Coordinates::cylindrical(rho.id, phi.id, z.id, &pool.inner)
                .map_err(vector_error_to_py)?
        };
        Ok(PyCoordinates {
            inner,
            pool: pool_py,
        })
    }

    /// Spherical ``(r, θ, φ)`` — scale factors ``(1, r, r sin θ)``.
    ///
    /// The **physics / ISO 80000-2** convention: ``θ`` is the polar angle from
    /// ``+z``, ``φ`` the azimuth, so ``x = r sin θ cos φ``,
    /// ``y = r sin θ sin φ``, ``z = r cos θ``. Right-handed in the order
    /// ``(r, θ, φ)``.
    #[staticmethod]
    fn spherical(
        py: Python<'_>,
        r: PyRef<PyExpr>,
        theta: PyRef<PyExpr>,
        phi: PyRef<PyExpr>,
    ) -> PyResult<PyCoordinates> {
        same_pool!("Coordinates.spherical"; r, theta, phi);
        let pool_py = r.pool.clone_ref(py);
        if !theta.pool.is(&pool_py) || !phi.pool.is(&pool_py) {
            return Err(pool_mismatch_err());
        }
        let inner = {
            let pool = pool_py.borrow(py);
            alkahest_core::vector::Coordinates::spherical(r.id, theta.id, phi.id, &pool.inner)
                .map_err(vector_error_to_py)?
        };
        Ok(PyCoordinates {
            inner,
            pool: pool_py,
        })
    }

    /// Derive a chart from its Cartesian embedding ``(x(u), y(u), z(u))``,
    /// **verifying orthogonality** before returning it.
    ///
    /// ``hᵢ = |∂r/∂uᵢ|``, and a pair is accepted only when
    /// ``∂r/∂uᵢ · ∂r/∂u_j`` is *proven* to vanish: an undecided inner product
    /// raises ``E-VEC-004`` rather than being assumed away. Every formula in
    /// this module is false on a skew chart, and false in a way that produces
    /// an ordinary-looking expression.
    #[staticmethod]
    #[pyo3(signature = (coordinates, embedding, label = None))]
    fn from_embedding(
        py: Python<'_>,
        coordinates: Vec<Bound<'_, PyAny>>,
        embedding: Vec<Bound<'_, PyAny>>,
        label: Option<String>,
    ) -> PyResult<PyCoordinates> {
        require_three(&coordinates, "Coordinates.from_embedding(coordinates=...)")?;
        require_three(&embedding, "Coordinates.from_embedding(embedding=...)")?;
        let pool_py = pool_from_items(py, &coordinates)
            .or_else(|| pool_from_items(py, &embedding))
            .ok_or_else(|| {
                PyTypeError::new_err(
                    "Coordinates.from_embedding could not determine an ExprPool: at least \
                     one coordinate or embedding component must be an Expr",
                )
            })?;
        let vars = coerce_vec3(&pool_py, &coordinates, py, "coordinates")?;
        let emb = coerce_vec3(&pool_py, &embedding, py, "embedding")?;
        let inner = {
            let pool = pool_py.borrow(py);
            alkahest_core::vector::Coordinates::from_embedding(
                vars,
                emb,
                label.unwrap_or_else(|| "custom".to_string()),
                &pool.inner,
            )
            .map_err(vector_error_to_py)?
        };
        Ok(PyCoordinates {
            inner,
            pool: pool_py,
        })
    }

    /// The three coordinate symbols, in constructor order.
    fn vars(&self, py: Python<'_>) -> Py<PyAny> {
        vec3_to_py(self.inner.vars(), &self.pool, py)
    }

    /// The three scale factors ``(h₁, h₂, h₃)``.
    fn scale_factors(&self, py: Python<'_>) -> Py<PyAny> {
        vec3_to_py(self.inner.scale_factors(), &self.pool, py)
    }

    /// The chart's name, for diagnostics.
    #[getter]
    fn label(&self) -> String {
        self.inner.label().to_string()
    }

    fn __repr__(&self, py: Python<'_>) -> String {
        let pool = self.pool.borrow(py);
        let vars = self.inner.vars();
        format!(
            "Coordinates({}, ({}, {}, {}))",
            self.inner.label(),
            pool.inner.display(vars[0]),
            pool.inner.display(vars[1]),
            pool.inner.display(vars[2]),
        )
    }
}

/// ``experimental.gradient(f, coords)`` — ``∇f`` in physical components.
#[pyfunction]
#[pyo3(name = "gradient")]
fn py_vector_gradient(
    py: Python<'_>,
    f: &Bound<'_, PyAny>,
    coords: PyRef<PyCoordinates>,
) -> PyResult<Py<PyAny>> {
    let pool_py = coords.pool.clone_ref(py);
    let fid = coerce_substituent(&pool_py, f, py)?;
    let out = {
        let pool = pool_py.borrow(py);
        alkahest_core::vector::gradient(fid, &coords.inner, &pool.inner)
            .map_err(vector_error_to_py)?
    };
    Ok(vec3_to_py(out, &pool_py, py))
}

/// ``experimental.divergence(field, coords)`` — ``∇·F``.
#[pyfunction]
#[pyo3(name = "divergence")]
fn py_vector_divergence(
    py: Python<'_>,
    field: Vec<Bound<'_, PyAny>>,
    coords: PyRef<PyCoordinates>,
) -> PyResult<PyExpr> {
    let pool_py = coords.pool.clone_ref(py);
    let f = coerce_vec3(&pool_py, &field, py, "divergence(field=...)")?;
    let id = {
        let pool = pool_py.borrow(py);
        alkahest_core::vector::divergence(&f, &coords.inner, &pool.inner)
            .map_err(vector_error_to_py)?
    };
    Ok(PyExpr { id, pool: pool_py })
}

/// ``experimental.curl(field, coords)`` — ``∇×F`` in a right-handed frame.
#[pyfunction]
#[pyo3(name = "curl")]
fn py_vector_curl(
    py: Python<'_>,
    field: Vec<Bound<'_, PyAny>>,
    coords: PyRef<PyCoordinates>,
) -> PyResult<Py<PyAny>> {
    let pool_py = coords.pool.clone_ref(py);
    let f = coerce_vec3(&pool_py, &field, py, "curl(field=...)")?;
    let out = {
        let pool = pool_py.borrow(py);
        alkahest_core::vector::curl(&f, &coords.inner, &pool.inner).map_err(vector_error_to_py)?
    };
    Ok(vec3_to_py(out, &pool_py, py))
}

/// ``experimental.laplacian(f, coords)`` — the scalar Laplacian ``∇²f``.
#[pyfunction]
#[pyo3(name = "laplacian")]
fn py_vector_laplacian_scalar(
    py: Python<'_>,
    f: &Bound<'_, PyAny>,
    coords: PyRef<PyCoordinates>,
) -> PyResult<PyExpr> {
    let pool_py = coords.pool.clone_ref(py);
    let fid = coerce_substituent(&pool_py, f, py)?;
    let id = {
        let pool = pool_py.borrow(py);
        alkahest_core::vector::laplacian(fid, &coords.inner, &pool.inner)
            .map_err(vector_error_to_py)?
    };
    Ok(PyExpr { id, pool: pool_py })
}

/// ``experimental.vector_laplacian(field, coords)`` — ``∇²F``, defined as
/// ``∇(∇·F) − ∇×(∇×F)``.
///
/// In Cartesian coordinates that equals the componentwise scalar Laplacian and
/// is computed that way. In every other chart it does **not**: applying
/// :func:`laplacian` to each physical component there is a silent error, and
/// this function exists so that nobody has to.
#[pyfunction]
#[pyo3(name = "vector_laplacian")]
fn py_vector_laplacian_vector(
    py: Python<'_>,
    field: Vec<Bound<'_, PyAny>>,
    coords: PyRef<PyCoordinates>,
) -> PyResult<Py<PyAny>> {
    let pool_py = coords.pool.clone_ref(py);
    let f = coerce_vec3(&pool_py, &field, py, "vector_laplacian(field=...)")?;
    let out = {
        let pool = pool_py.borrow(py);
        alkahest_core::vector::vector_laplacian(&f, &coords.inner, &pool.inner)
            .map_err(vector_error_to_py)?
    };
    Ok(vec3_to_py(out, &pool_py, py))
}

fn vec3_pair(
    py: Python<'_>,
    a: &[Bound<'_, PyAny>],
    b: &[Bound<'_, PyAny>],
    what: &str,
) -> PyResult<(Py<PyExprPool>, [ExprId; 3], [ExprId; 3])> {
    let pool_py = pool_from_items(py, a)
        .or_else(|| pool_from_items(py, b))
        .ok_or_else(|| {
            PyTypeError::new_err(format!(
                "{what} could not determine an ExprPool: at least one component must be an Expr"
            ))
        })?;
    let av = coerce_vec3(&pool_py, a, py, what)?;
    let bv = coerce_vec3(&pool_py, b, py, what)?;
    Ok((pool_py, av, bv))
}

/// ``experimental.dot(a, b)`` — ``Σ aᵢbᵢ`` in an orthonormal frame.
#[pyfunction]
#[pyo3(name = "dot")]
fn py_vector_dot(
    py: Python<'_>,
    a: Vec<Bound<'_, PyAny>>,
    b: Vec<Bound<'_, PyAny>>,
) -> PyResult<PyExpr> {
    let (pool_py, av, bv) = vec3_pair(py, &a, &b, "dot(a, b)")?;
    let id = {
        let pool = pool_py.borrow(py);
        alkahest_core::vector::dot(&av, &bv, &pool.inner)
    };
    Ok(PyExpr { id, pool: pool_py })
}

/// ``experimental.cross(a, b)`` — ``a × b`` in a **right-handed** orthonormal
/// frame, so ``ê₁ × ê₂ = ê₃``.
#[pyfunction]
#[pyo3(name = "cross")]
fn py_vector_cross(
    py: Python<'_>,
    a: Vec<Bound<'_, PyAny>>,
    b: Vec<Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let (pool_py, av, bv) = vec3_pair(py, &a, &b, "cross(a, b)")?;
    let out = {
        let pool = pool_py.borrow(py);
        alkahest_core::vector::cross(&av, &bv, &pool.inner)
    };
    Ok(vec3_to_py(out, &pool_py, py))
}

/// ``experimental.norm(a)`` — ``√(a·a)``, the Euclidean length of a real
/// 3-vector.
#[pyfunction]
#[pyo3(name = "norm")]
fn py_vector_norm(py: Python<'_>, a: Vec<Bound<'_, PyAny>>) -> PyResult<PyExpr> {
    let pool_py = pool_from_items(py, &a).ok_or_else(|| {
        PyTypeError::new_err(
            "norm(a) could not determine an ExprPool: at least one component must be an Expr",
        )
    })?;
    let av = coerce_vec3(&pool_py, &a, py, "norm(a)")?;
    let id = {
        let pool = pool_py.borrow(py);
        alkahest_core::vector::norm(&av, &pool.inner)
    };
    Ok(PyExpr { id, pool: pool_py })
}

/// A Hamilton quaternion ``w + xi + yj + zk``.
///
/// ``i² = j² = k² = ijk = −1``, so ``ij = k`` and ``ji = −k``: ``*`` does not
/// commute. :meth:`rotate` is the **active** rotation ``v ↦ q v q⁻¹`` in a
/// right-handed frame, and composition follows from it —
/// ``(q1 * q2)`` applies ``q2`` first, and
/// ``(q1 * q2).to_rotation_matrix() == q1.to_rotation_matrix() @
/// q2.to_rotation_matrix()``.
#[pyclass(from_py_object, name = "Quaternion", module = "alkahest.experimental")]
struct PyQuaternion {
    inner: alkahest_core::algebra::quaternion::Quaternion,
    pool: Py<PyExprPool>,
}

impl Clone for PyQuaternion {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner,
            pool: clone_py(&self.pool),
        }
    }
}

impl PyQuaternion {
    fn wrap(
        inner: alkahest_core::algebra::quaternion::Quaternion,
        pool: &Py<PyExprPool>,
        py: Python<'_>,
    ) -> PyQuaternion {
        PyQuaternion {
            inner,
            pool: pool.clone_ref(py),
        }
    }

    fn expr(&self, id: ExprId, py: Python<'_>) -> PyExpr {
        PyExpr {
            id,
            pool: self.pool.clone_ref(py),
        }
    }
}

#[pymethods]
impl PyQuaternion {
    /// ``Quaternion(w, x, y, z, pool=None)``.
    ///
    /// Each component may be an :class:`Expr`, a :class:`DerivedResult`, or a
    /// Python number. Numbers are coerced into the pool the symbolic
    /// components live in; if all four are numbers, pass ``pool=`` explicitly,
    /// because there is nothing to infer it from.
    #[new]
    #[pyo3(signature = (w, x, y, z, pool = None))]
    fn __new__(
        py: Python<'_>,
        w: Bound<'_, PyAny>,
        x: Bound<'_, PyAny>,
        y: Bound<'_, PyAny>,
        z: Bound<'_, PyAny>,
        pool: Option<Py<PyExprPool>>,
    ) -> PyResult<PyQuaternion> {
        let items = [w, x, y, z];
        let pool_py = match pool {
            Some(p) => p,
            None => pool_from_items(py, &items).ok_or_else(|| {
                PyTypeError::new_err(
                    "Quaternion could not determine an ExprPool: pass at least one Expr \
                     component, or the pool= keyword",
                )
            })?,
        };
        let mut c = Vec::with_capacity(4);
        for item in &items {
            c.push(coerce_substituent(&pool_py, item, py)?);
        }
        Ok(PyQuaternion {
            inner: alkahest_core::algebra::quaternion::Quaternion::new(c[0], c[1], c[2], c[3]),
            pool: pool_py,
        })
    }

    /// The multiplicative identity ``1``.
    #[staticmethod]
    fn identity(py: Python<'_>, pool: Py<PyExprPool>) -> PyQuaternion {
        let inner = {
            let p = pool.borrow(py);
            alkahest_core::algebra::quaternion::Quaternion::identity(&p.inner)
        };
        PyQuaternion { inner, pool }
    }

    /// The real part ``w``.
    #[getter]
    fn w(&self, py: Python<'_>) -> PyExpr {
        self.expr(self.inner.w(), py)
    }

    /// The ``i`` component.
    #[getter]
    fn x(&self, py: Python<'_>) -> PyExpr {
        self.expr(self.inner.x(), py)
    }

    /// The ``j`` component.
    #[getter]
    fn y(&self, py: Python<'_>) -> PyExpr {
        self.expr(self.inner.y(), py)
    }

    /// The ``k`` component.
    #[getter]
    fn z(&self, py: Python<'_>) -> PyExpr {
        self.expr(self.inner.z(), py)
    }

    /// ``(w, x, y, z)``, scalar first.
    fn components(&self, py: Python<'_>) -> Py<PyAny> {
        let c = self.inner.components();
        crate::pytuple(py, c.iter().map(|&id| self.expr(id, py).to_py_any(py))).to_py_any(py)
    }

    /// ``(x, y, z)`` — the vector part.
    fn vector_part(&self, py: Python<'_>) -> Py<PyAny> {
        vec3_to_py(self.inner.vector_part(), &self.pool, py)
    }

    /// The **Hamilton product**. Not commutative: ``i * j == k`` while
    /// ``j * i == -k``.
    fn __mul__(&self, py: Python<'_>, other: PyRef<PyQuaternion>) -> PyResult<PyQuaternion> {
        if !other.pool.is(&self.pool) {
            return Err(pool_mismatch_err());
        }
        let inner = {
            let p = self.pool.borrow(py);
            self.inner.mul(&other.inner, &p.inner)
        };
        Ok(PyQuaternion::wrap(inner, &self.pool, py))
    }

    fn __add__(&self, py: Python<'_>, other: PyRef<PyQuaternion>) -> PyResult<PyQuaternion> {
        if !other.pool.is(&self.pool) {
            return Err(pool_mismatch_err());
        }
        let inner = {
            let p = self.pool.borrow(py);
            self.inner.add(&other.inner, &p.inner)
        };
        Ok(PyQuaternion::wrap(inner, &self.pool, py))
    }

    fn __sub__(&self, py: Python<'_>, other: PyRef<PyQuaternion>) -> PyResult<PyQuaternion> {
        if !other.pool.is(&self.pool) {
            return Err(pool_mismatch_err());
        }
        let inner = {
            let p = self.pool.borrow(py);
            self.inner.sub(&other.inner, &p.inner)
        };
        Ok(PyQuaternion::wrap(inner, &self.pool, py))
    }

    fn __neg__(&self, py: Python<'_>) -> PyQuaternion {
        let inner = {
            let p = self.pool.borrow(py);
            let neg = p.inner.integer(-1_i32);
            self.inner.scale(neg, &p.inner)
        };
        PyQuaternion::wrap(inner, &self.pool, py)
    }

    fn __eq__(&self, other: PyRef<PyQuaternion>) -> bool {
        self.inner == other.inner && other.pool.is(&self.pool)
    }

    /// ``q̄ = w − xi − yj − zk``.
    fn conjugate(&self, py: Python<'_>) -> PyQuaternion {
        let inner = {
            let p = self.pool.borrow(py);
            self.inner.conjugate(&p.inner)
        };
        PyQuaternion::wrap(inner, &self.pool, py)
    }

    /// ``|q|² = w² + x² + y² + z²``.
    fn norm_squared(&self, py: Python<'_>) -> PyExpr {
        let id = {
            let p = self.pool.borrow(py);
            self.inner.norm_squared(&p.inner)
        };
        self.expr(id, py)
    }

    /// ``|q| = √(w² + x² + y² + z²)``.
    fn norm(&self, py: Python<'_>) -> PyExpr {
        let id = {
            let p = self.pool.borrow(py);
            self.inner.norm(&p.inner)
        };
        self.expr(id, py)
    }

    /// ``q⁻¹ = q̄/|q|²``.
    ///
    /// Raises ``E-QUAT-001`` when ``|q|²`` is zero or its vanishing could not
    /// be decided.
    fn inverse(&self, py: Python<'_>) -> PyResult<PyQuaternion> {
        let inner = {
            let p = self.pool.borrow(py);
            self.inner
                .inverse(&p.inner)
                .map_err(quaternion_error_to_py)?
        };
        Ok(PyQuaternion::wrap(inner, &self.pool, py))
    }

    /// ``q/|q|``. Raises ``E-QUAT-001`` for a zero or undecided norm.
    fn normalize(&self, py: Python<'_>) -> PyResult<PyQuaternion> {
        let inner = {
            let p = self.pool.borrow(py);
            self.inner
                .normalize(&p.inner)
                .map_err(quaternion_error_to_py)?
        };
        Ok(PyQuaternion::wrap(inner, &self.pool, py))
    }

    /// The **active** rotation ``v ↦ q v q⁻¹``, returned as a 3-tuple.
    ///
    /// ``q`` need not be a unit quaternion — the operator is invariant under
    /// ``q ↦ λq``. Raises ``E-QUAT-001`` for a zero or undecided norm.
    fn rotate(&self, py: Python<'_>, v: Vec<Bound<'_, PyAny>>) -> PyResult<Py<PyAny>> {
        let vv = coerce_vec3(&self.pool, &v, py, "Quaternion.rotate(v)")?;
        let out = {
            let p = self.pool.borrow(py);
            self.inner
                .rotate(&vv, &p.inner)
                .map_err(quaternion_error_to_py)?
        };
        Ok(vec3_to_py(out, &self.pool, py))
    }

    /// The 3×3 :class:`~alkahest.Matrix` ``R`` with ``R @ v == q.rotate(v)``.
    fn to_rotation_matrix(&self, py: Python<'_>) -> PyResult<PyMatrix> {
        let inner = {
            let p = self.pool.borrow(py);
            self.inner
                .to_rotation_matrix(&p.inner)
                .map_err(quaternion_error_to_py)?
        };
        Ok(PyMatrix {
            inner,
            pool: self.pool.clone_ref(py),
        })
    }

    /// ``(axis, angle)`` with ``angle = 2·atan2(|v|, w)`` and ``axis = v/|v|``.
    ///
    /// Raises ``E-QUAT-002`` when the vector part is zero: ``q`` is then a real
    /// scalar, the rotation is the identity, and *every* unit vector is an axis
    /// for it. There is no axis to return, and returning the conventional
    /// ``(0, 0, 1)`` would be a stated answer to a question with no answer.
    fn to_axis_angle(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let (axis, angle) = {
            let p = self.pool.borrow(py);
            self.inner
                .to_axis_angle(&p.inner)
                .map_err(quaternion_error_to_py)?
        };
        PyTuple::new(
            py,
            [
                vec3_to_py(axis, &self.pool, py),
                self.expr(angle, py).into_py_any(py)?,
            ],
        )?
        .into_py_any(py)
    }

    /// ``q = cos(θ/2) + sin(θ/2)·û`` for a rotation of ``angle`` about
    /// ``axis``, right-handed.
    ///
    /// ``axis`` is normalised internally. Raises ``E-QUAT-001`` when it is the
    /// zero vector — that picks out no axis.
    #[staticmethod]
    fn from_axis_angle(
        py: Python<'_>,
        axis: Vec<Bound<'_, PyAny>>,
        angle: &Bound<'_, PyAny>,
    ) -> PyResult<PyQuaternion> {
        let mut items = axis.clone();
        items.push(angle.clone());
        let pool_py = pool_from_items(py, &items).ok_or_else(|| {
            PyTypeError::new_err(
                "Quaternion.from_axis_angle could not determine an ExprPool: the axis or the \
                 angle must contain an Expr",
            )
        })?;
        let ax = coerce_vec3(&pool_py, &axis, py, "Quaternion.from_axis_angle(axis)")?;
        let ang = coerce_substituent(&pool_py, angle, py)?;
        let inner = {
            let p = pool_py.borrow(py);
            alkahest_core::algebra::quaternion::Quaternion::from_axis_angle(&ax, ang, &p.inner)
                .map_err(quaternion_error_to_py)?
        };
        Ok(PyQuaternion {
            inner,
            pool: pool_py,
        })
    }

    /// Recover a unit quaternion from a **numeric** proper rotation matrix.
    ///
    /// Raises ``E-QUAT-003`` unless the matrix is 3×3, every entry evaluates to
    /// a finite number, ``RᵀR = I``, ``det R = +1``, *and* the recovered
    /// quaternion reproduces the matrix. Symbolic entries refuse: the branch
    /// selection is a comparison between entries, and there is none to make on
    /// a symbol.
    #[staticmethod]
    fn from_rotation_matrix(py: Python<'_>, m: PyRef<PyMatrix>) -> PyResult<PyQuaternion> {
        let pool_py = m.pool.clone_ref(py);
        let inner = {
            let p = pool_py.borrow(py);
            alkahest_core::algebra::quaternion::Quaternion::from_rotation_matrix(&m.inner, &p.inner)
                .map_err(quaternion_error_to_py)?
        };
        Ok(PyQuaternion {
            inner,
            pool: pool_py,
        })
    }

    /// Simplify all four components.
    fn simplify(&self, py: Python<'_>) -> PyQuaternion {
        let inner = {
            let p = self.pool.borrow(py);
            self.inner.simplified(&p.inner)
        };
        PyQuaternion::wrap(inner, &self.pool, py)
    }

    fn __repr__(&self, py: Python<'_>) -> String {
        let p = self.pool.borrow(py);
        let c = self.inner.components();
        format!(
            "Quaternion({}, {}, {}, {})",
            p.inner.display(c[0]),
            p.inner.display(c[1]),
            p.inner.display(c[2]),
            p.inner.display(c[3]),
        )
    }
}

// ---------------------------------------------------------------------------
// Information theory: the two-distribution quantities
// ---------------------------------------------------------------------------

/// The `base` argument's id, checked against the law's pool.
fn base_id(d: &PyDistribution, base: Option<PyRef<PyExpr>>) -> PyResult<Option<ExprId>> {
    match base {
        Some(b) if !b.pool.is(&d.pool) => Err(pool_mismatch_err()),
        Some(b) => {
            guard_depth(&b.pool.borrow(b.py()).inner, b.id)?;
            Ok(Some(b.id))
        }
        None => Ok(None),
    }
}

/// Shared body: run a two-distribution route, drain the side-condition channel
/// on both paths, and hand back the value.
fn prob_pair<F>(py: Python<'_>, p: &PyDistribution, q: &PyDistribution, f: F) -> PyResult<PyExpr>
where
    F: FnOnce(
        &CoreDistribution,
        &CoreDistribution,
        &alkahest_core::ExprPool,
    ) -> Result<alkahest_core::deriv::DerivedExpr<ExprId>, CoreProbError>,
{
    reset_prob_side_conditions();
    // Two laws built in different pools share no `ExprId` meanings, and the
    // result of reading one law's ids through the other's pool is not an error
    // — it is a different, well-formed expression. Checked, like every other
    // two-operand route here.
    if !p.pool.is(&q.pool) {
        return Err(pool_mismatch_err());
    }
    let pool_ref = p.pool.borrow(py);
    let out = f(&p.inner, &q.inner, &pool_ref.inner);
    capture_prob_side_conditions(&pool_ref.inner);
    let out = out.map_err(prob_error_to_py)?;
    Ok(PyExpr {
        id: out.value,
        pool: p.pool.clone_ref(py),
    })
}

/// ``kl_divergence(p, q, base=None)`` — ``D(P||Q) = int p log(p/q)``, verified.
///
/// **Not a distance.** It is not symmetric — ``D(Exponential(1)||Exponential(4))``
/// and ``D(Exponential(4)||Exponential(1))`` are different numbers — it fails
/// the triangle inequality, and it is ``+inf`` whenever ``P`` charges a set
/// ``Q`` gives probability zero.
///
/// That last one is gated rather than documented, because the closed form does
/// not fail there — it returns a clean finite number. ``D(Uniform(0,1) ||
/// Uniform(0,1/2))`` substituted through ``log((b2-a2)/(b1-a1))`` is
/// ``log(1/2) = -0.693``: finite, plausible, and a *negative* KL divergence,
/// which Gibbs' inequality forbids. So:
///
/// - supports decidably nested: the closed form, checked against quadrature of
///   ``int p log(p/q)``;
/// - decidably not nested: ``E-PROB-006``, saying the value is ``+inf``. A
///   verdict, not a refusal to try;
/// - undecidable (symbolic endpoints): the closed form, with the containment
///   published on :func:`prob_side_conditions`.
///
/// ``P`` and ``Q`` must be the same family; a cross-family divergence raises
/// ``E-PROB-002`` rather than a guess. Two ``Binomial``s need the same ``n``.
#[pyfunction]
#[pyo3(name = "kl_divergence", signature = (p, q, base=None))]
fn py_kl_divergence(
    py: Python<'_>,
    p: PyRef<PyDistribution>,
    q: PyRef<PyDistribution>,
    base: Option<PyRef<PyExpr>>,
) -> PyResult<PyExpr> {
    same_pool!("kl_divergence"; p, q, base);
    let b = base_id(&p, base)?;
    prob_pair(py, &p, &q, |a, c, pool| core_kl_divergence(a, c, b, pool))
}

/// ``cross_entropy(p, q, base=None)`` — ``H(P, Q) = -int p log q``, verified.
///
/// Assembled as ``H(P) + D(P||Q)`` from the entropy table and the divergence
/// table, and then checked against ``-E_P[log q]``, which is neither of them.
/// That makes the identity an assertion the numeric gate can falsify: an error
/// in either table shows up here, and only a pair of errors that cancel exactly
/// would survive.
///
/// Refuses wherever :meth:`Distribution.entropy` or :func:`kl_divergence`
/// refuses — in particular ``Poisson``, whose entropy has no closed form, and
/// non-nested supports, which are ``+inf``.
#[pyfunction]
#[pyo3(name = "cross_entropy", signature = (p, q, base=None))]
fn py_cross_entropy(
    py: Python<'_>,
    p: PyRef<PyDistribution>,
    q: PyRef<PyDistribution>,
    base: Option<PyRef<PyExpr>>,
) -> PyResult<PyExpr> {
    same_pool!("cross_entropy"; p, q, base);
    let b = base_id(&p, base)?;
    prob_pair(py, &p, &q, |a, c, pool| core_cross_entropy(a, c, b, pool))
}

/// ``mutual_information_independent(x, y, base=None)`` — ``I(X; Y) = 0``,
/// **assuming independence**.
///
/// The assumption is in the name because nothing can check it: a pair of
/// marginals does not record whether they are independent, and under dependence
/// the answer is wrong by the whole of ``I`` with nothing in the return value
/// to say so. Same contract as :func:`variance_affine_independent`. If you
/// cannot assert independence, do not call this.
///
/// There is deliberately **no dependent case**. ``I = -log(1 - rho^2)/2`` for a
/// bivariate normal would need a joint-distribution type, and this module has
/// none; adding one whose sole purpose was to host that formula would be a
/// worse answer than not having the formula.
#[pyfunction]
#[pyo3(name = "mutual_information_independent", signature = (x, y, base=None))]
fn py_mutual_information_independent(
    py: Python<'_>,
    x: PyRef<PyDistribution>,
    y: PyRef<PyDistribution>,
    base: Option<PyRef<PyExpr>>,
) -> PyResult<PyExpr> {
    same_pool!("mutual_information_independent"; x, y, base);
    let b = base_id(&x, base)?;
    prob_pair(py, &x, &y, |a, c, pool| {
        core_mutual_information_independent(a, c, b, pool)
    })
}

#[pymodule(gil_used = true)]
fn alkahest(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Before anything in this module can reach GMP: install the allocation
    // accounting that `Budget(max_bytes=...)` and the address-space guard are
    // measured against. Idempotent, and cheap enough to be unconditional —
    // two relaxed atomics per GMP allocation. Without it an exact-rational
    // solve that outgrows the machine `abort()`s the interpreter with
    // `GNU MP: Cannot allocate memory`, which no `except` clause can catch.
    alkahest_core::budget::install_memory_accounting();
    group::register(m)?;
    bigint::register(m)?;
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(set_lean_certificate_mode, m)?)?;
    m.add_function(wrap_pyfunction!(lean_certificate_mode, m)?)?;
    character::register(m)?;
    coding::register(m)?;
    ffield::register(m)?;
    fpgroup::register(m)?;
    pde::register(m)?;
    pde_second_order::register(m)?;
    pde_m3::register(m)?;
    pde_m4::register(m)?;
    pde_m5::register(m)?;
    pde_m6::register(m)?;
    lean_tactic::register(m)?;
    pde_green_gaps::register(m)?;
    pde_many_body::register(m)?;
    lattice::register(m)?;
    linprog::register(m)?;
    fex::register(m)?;
    matgroup::register(m)?;
    mol::register(m)?;
    m.add_function(wrap_pyfunction!(py_derived_result_context_simplify, m)?)?;
    m.add_function(wrap_pyfunction!(py_simplify, m)?)?;
    m.add_function(wrap_pyfunction!(py_simplify_core, m)?)?;
    m.add_function(wrap_pyfunction!(py_simplify_egraph, m)?)?;
    m.add_function(wrap_pyfunction!(py_simplify_egraph_with, m)?)?;
    m.add_class::<PyEgraphConfig>()?;
    m.add_function(wrap_pyfunction!(py_simplify_with, m)?)?;
    m.add_function(wrap_pyfunction!(py_simplify_expanded, m)?)?;
    m.add_function(wrap_pyfunction!(py_simplify_trig, m)?)?;
    m.add_function(wrap_pyfunction!(py_simplify_trig_normal_form, m)?)?;
    m.add_function(wrap_pyfunction!(py_simplify_log_exp, m)?)?;
    m.add_function(wrap_pyfunction!(py_zero_test, m)?)?;
    m.add_function(wrap_pyfunction!(py_to_real_form, m)?)?;
    m.add_function(wrap_pyfunction!(py_rewrite_piecewise, m)?)?;
    m.add_function(wrap_pyfunction!(py_evaluate, m)?)?;
    m.add_function(wrap_pyfunction!(py_diff, m)?)?;
    m.add_function(wrap_pyfunction!(py_diff_forward, m)?)?;
    m.add_function(wrap_pyfunction!(py_integrate, m)?)?;
    m.add_function(wrap_pyfunction!(py_integrate_definite, m)?)?;
    m.add_class::<PyParallelRischResult>()?;
    m.add_function(wrap_pyfunction!(py_integrate_parallel_risch, m)?)?;
    m.add_function(wrap_pyfunction!(py_apart, m)?)?;
    m.add_function(wrap_pyfunction!(py_residue, m)?)?;
    m.add_function(wrap_pyfunction!(py_series, m)?)?;
    m.add_function(wrap_pyfunction!(py_limit, m)?)?;
    m.add_function(wrap_pyfunction!(py_sum_indefinite, m)?)?;
    m.add_function(wrap_pyfunction!(py_sum_definite, m)?)?;
    m.add_function(wrap_pyfunction!(py_product_indefinite, m)?)?;
    m.add_function(wrap_pyfunction!(py_product_definite, m)?)?;
    m.add_function(wrap_pyfunction!(py_solve_linear_recurrence_homogeneous, m)?)?;
    m.add_function(wrap_pyfunction!(py_rsolve, m)?)?;
    m.add_function(wrap_pyfunction!(py_verify_wz_pair, m)?)?;
    // P1 item 10 — asymptotic expansion at scale
    m.add_class::<PyAsymptoticReport>()?;
    m.add_class::<PyPuiseuxExpansion>()?;
    // Vector calculus and quaternions (experimental surface)
    m.add_class::<PyCoordinates>()?;
    m.add_class::<PyQuaternion>()?;
    m.add("VectorError", m.py().get_type::<PyVectorError>())?;
    m.add("QuaternionError", m.py().get_type::<PyQuaternionError>())?;
    m.add_function(wrap_pyfunction!(py_vector_gradient, m)?)?;
    m.add_function(wrap_pyfunction!(py_vector_divergence, m)?)?;
    m.add_function(wrap_pyfunction!(py_vector_curl, m)?)?;
    m.add_function(wrap_pyfunction!(py_vector_laplacian_scalar, m)?)?;
    m.add_function(wrap_pyfunction!(py_vector_laplacian_vector, m)?)?;
    m.add_function(wrap_pyfunction!(py_vector_dot, m)?)?;
    m.add_function(wrap_pyfunction!(py_vector_cross, m)?)?;
    m.add_function(wrap_pyfunction!(py_vector_norm, m)?)?;
    funcfield::register(m)?;
    stabilizer::register(m)?;
    numfield::register(m)?;
    theta::register(m)?;
    units::register(m)?;
    tensor::register(m)?;
    joint_prob::register(m)?;
    orthopoly::register(m)?;
    many_body::register(m)?;
    noncommutative::register(m)?;
    specfun::register(m)?;
    primitives::register(m)?;
    verified_ode::register(m)?;
    energy_bounds::register(m)?;
    m.add_function(wrap_pyfunction!(py_euler_maclaurin, m)?)?;
    m.add_function(wrap_pyfunction!(py_coefficient_asymptotics, m)?)?;
    // P1 item 7 — creative telescoping / holonomic (D-finite) machinery
    m.add_class::<PyZeilbergerCertificate>()?;
    m.add_function(wrap_pyfunction!(py_zeilberger, m)?)?;
    // M4(b) — q-analogue creative telescoping
    m.add_class::<PyQZeilbergerCertificate>()?;
    m.add_class::<PyQRootOfUnitySpecialization>()?;
    m.add_function(wrap_pyfunction!(py_q_zeilberger, m)?)?;
    m.add_function(wrap_pyfunction!(py_cyclotomic_polynomial, m)?)?;
    // M4 — double-sum (Apagodu–Zeilberger) creative telescoping
    m.add_class::<PyTelescoping2dCertificate>()?;
    m.add_function(wrap_pyfunction!(py_telescope2d, m)?)?;
    // M4 extension — arbitrary-m-bound-index generalization
    m.add_class::<PyTelescopingMdCertificate>()?;
    m.add_function(wrap_pyfunction!(py_telescope_md, m)?)?;
    // M6 — modular / p-adic evaluation of holonomic sequences
    m.add_class::<PyModularRecurrence>()?;
    m.add_class::<PyModularEvaluation>()?;
    m.add_function(wrap_pyfunction!(py_binomial_mod, m)?)?;
    // M5 — recurrence -> asymptotics (Poincaré–Perron)
    m.add_class::<PyRecurrenceAsymptotics>()?;
    m.add_function(wrap_pyfunction!(py_asymptotics_from_recurrence, m)?)?;
    m.add_function(wrap_pyfunction!(match_pattern, m)?)?;
    m.add_function(wrap_pyfunction!(make_rule, m)?)?;
    m.add_function(wrap_pyfunction!(py_subs, m)?)?;
    m.add_function(wrap_pyfunction!(sin, m)?)?;
    m.add_function(wrap_pyfunction!(cos, m)?)?;
    m.add_function(wrap_pyfunction!(exp, m)?)?;
    m.add_function(wrap_pyfunction!(log, m)?)?;
    m.add_function(wrap_pyfunction!(sqrt, m)?)?;
    m.add_function(wrap_pyfunction!(conjugate, m)?)?;
    m.add_function(wrap_pyfunction!(re, m)?)?;
    m.add_function(wrap_pyfunction!(im, m)?)?;
    m.add_function(wrap_pyfunction!(arg, m)?)?;
    // V1-12: expanded primitive registry
    m.add_function(wrap_pyfunction!(tan, m)?)?;
    m.add_function(wrap_pyfunction!(sinh, m)?)?;
    m.add_function(wrap_pyfunction!(cosh, m)?)?;
    m.add_function(wrap_pyfunction!(tanh, m)?)?;
    m.add_function(wrap_pyfunction!(asin, m)?)?;
    m.add_function(wrap_pyfunction!(acos, m)?)?;
    m.add_function(wrap_pyfunction!(atan, m)?)?;
    m.add_function(wrap_pyfunction!(asinh, m)?)?;
    m.add_function(wrap_pyfunction!(acosh, m)?)?;
    m.add_function(wrap_pyfunction!(atanh, m)?)?;
    m.add_function(wrap_pyfunction!(erf, m)?)?;
    m.add_function(wrap_pyfunction!(erfc, m)?)?;
    m.add_function(wrap_pyfunction!(erfi, m)?)?;
    // Exponential-integral family
    m.add_function(wrap_pyfunction!(exp_integral_ei, m)?)?;
    m.add_function(wrap_pyfunction!(log_integral, m)?)?;
    m.add_function(wrap_pyfunction!(sin_integral, m)?)?;
    m.add_function(wrap_pyfunction!(cos_integral, m)?)?;
    m.add_function(wrap_pyfunction!(sinh_integral, m)?)?;
    m.add_function(wrap_pyfunction!(cosh_integral, m)?)?;
    m.add_function(wrap_pyfunction!(abs_expr, m)?)?;
    m.add_function(wrap_pyfunction!(sign, m)?)?;
    m.add_function(wrap_pyfunction!(floor, m)?)?;
    m.add_function(wrap_pyfunction!(ceil, m)?)?;
    m.add_function(wrap_pyfunction!(round_expr, m)?)?;
    m.add_function(wrap_pyfunction!(gamma, m)?)?;
    m.add_function(wrap_pyfunction!(lambert_w, m)?)?;
    m.add_function(wrap_pyfunction!(lambert_wm1, m)?)?;
    m.add_function(wrap_pyfunction!(digamma, m)?)?;
    m.add_function(wrap_pyfunction!(bessel_j0, m)?)?;
    m.add_function(wrap_pyfunction!(bessel_j1, m)?)?;
    // 3.10.0 special functions.
    m.add_function(wrap_pyfunction!(trigamma, m)?)?;
    m.add_function(wrap_pyfunction!(fresnels, m)?)?;
    m.add_function(wrap_pyfunction!(fresnelc, m)?)?;
    m.add_function(wrap_pyfunction!(dilog, m)?)?;
    m.add_function(wrap_pyfunction!(heaviside, m)?)?;
    m.add_function(wrap_pyfunction!(dirac_delta, m)?)?;
    // Experimental calculus / ODE / transform surface (PRs #152–#161).
    m.add_function(wrap_pyfunction!(py_dsolve, m)?)?;
    m.add_function(wrap_pyfunction!(py_dsolve_system, m)?)?;
    m.add_function(wrap_pyfunction!(py_dsolve_certificate, m)?)?;
    m.add_function(wrap_pyfunction!(py_pde_kernel_certificate, m)?)?;
    m.add_function(wrap_pyfunction!(py_laplace_transform, m)?)?;
    m.add_function(wrap_pyfunction!(py_inverse_laplace_transform, m)?)?;
    m.add_function(wrap_pyfunction!(py_fourier_transform, m)?)?;
    m.add_function(wrap_pyfunction!(py_inverse_fourier_transform, m)?)?;
    m.add_function(wrap_pyfunction!(py_z_transform, m)?)?;
    m.add_function(wrap_pyfunction!(py_inverse_z_transform, m)?)?;
    m.add_function(wrap_pyfunction!(py_transform_side_conditions, m)?)?;
    m.add_function(wrap_pyfunction!(py_apart_side_conditions, m)?)?;
    m.add_function(wrap_pyfunction!(py_multilimit, m)?)?;
    m.add_function(wrap_pyfunction!(py_asymptotic_expand, m)?)?;
    m.add_function(wrap_pyfunction!(py_puiseux_series, m)?)?;
    m.add_function(wrap_pyfunction!(py_dist_normal, m)?)?;
    m.add_function(wrap_pyfunction!(py_dist_log_normal, m)?)?;
    m.add_function(wrap_pyfunction!(py_dist_uniform, m)?)?;
    m.add_function(wrap_pyfunction!(py_dist_exponential, m)?)?;
    m.add_function(wrap_pyfunction!(py_dist_gamma, m)?)?;
    m.add_function(wrap_pyfunction!(py_dist_beta, m)?)?;
    m.add_function(wrap_pyfunction!(py_dist_bernoulli, m)?)?;
    m.add_function(wrap_pyfunction!(py_dist_binomial, m)?)?;
    m.add_function(wrap_pyfunction!(py_dist_poisson, m)?)?;
    m.add_function(wrap_pyfunction!(py_prob_side_conditions, m)?)?;
    m.add_function(wrap_pyfunction!(py_expectation, m)?)?;
    m.add_function(wrap_pyfunction!(py_expectation_affine, m)?)?;
    m.add_function(wrap_pyfunction!(py_variance_affine_independent, m)?)?;
    m.add_class::<PyDistribution>()?;
    m.add_function(wrap_pyfunction!(py_kl_divergence, m)?)?;
    m.add_function(wrap_pyfunction!(py_cross_entropy, m)?)?;
    m.add_function(wrap_pyfunction!(py_mutual_information_independent, m)?)?;
    m.add_function(wrap_pyfunction!(py_series_solve, m)?)?;
    m.add_class::<PyFps>()?;
    m.add_function(wrap_pyfunction!(atan2, m)?)?;
    m.add_function(wrap_pyfunction!(min_expr, m)?)?;
    m.add_function(wrap_pyfunction!(max_expr, m)?)?;
    m.add_function(wrap_pyfunction!(elliptic_k, m)?)?;
    m.add_function(wrap_pyfunction!(elliptic_e, m)?)?;
    m.add_function(wrap_pyfunction!(elliptic_f, m)?)?;
    m.add_function(wrap_pyfunction!(elliptic_pi, m)?)?;
    m.add_function(wrap_pyfunction!(jacobi_sn, m)?)?;
    m.add_function(wrap_pyfunction!(jacobi_cn, m)?)?;
    m.add_function(wrap_pyfunction!(jacobi_dn, m)?)?;
    m.add_function(wrap_pyfunction!(jacobi_am, m)?)?;
    m.add_function(wrap_pyfunction!(weierstrass_wp, m)?)?;
    m.add_function(wrap_pyfunction!(weierstrass_wp_prime, m)?)?;
    m.add_class::<PyDomain>()?;
    m.add_class::<PyExprPool>()?;
    m.add_class::<PyExpr>()?;
    m.add_class::<PyEvaluationResult>()?;
    m.add_class::<PyAssumptions>()?;
    m.add_class::<PyDerivedResult>()?;
    m.add_class::<PySeries>()?;
    m.add_class::<PyUniPoly>()?;
    m.add_class::<PyMultiPoly>()?;
    m.add_class::<PyUniPolyFactorization>()?;
    m.add_class::<PyMultiPolyFactorization>()?;
    m.add_class::<PyUniPolyFactorModP>()?;
    m.add_class::<PyRationalFunction>()?;
    m.add_class::<PyRewriteRule>()?;
    // Phase 14
    m.add_function(wrap_pyfunction!(py_grad, m)?)?;
    m.add_function(wrap_pyfunction!(py_euler_lagrange, m)?)?;
    m.add_function(wrap_pyfunction!(py_functions_to_symbols, m)?)?;
    m.add_function(wrap_pyfunction!(py_replace_function, m)?)?;
    m.add_function(wrap_pyfunction!(_is_undefined_function_name, m)?)?;
    m.add_function(wrap_pyfunction!(py_may_need_real_form, m)?)?;
    // Phase 15
    m.add_function(wrap_pyfunction!(py_jacobian, m)?)?;
    m.add_class::<PyMatrix>()?;
    m.add_function(wrap_pyfunction!(py_matrix_exp_side_conditions, m)?)?;
    m.add_function(wrap_pyfunction!(py_matrix_inverse_side_conditions, m)?)?;
    m.add_function(wrap_pyfunction!(py_matrix_rank_side_conditions, m)?)?;
    // Phase 16
    m.add_class::<PyODE>()?;
    m.add_function(wrap_pyfunction!(py_lower_to_first_order, m)?)?;
    // Phase 16b — numeric ODE integrators
    m.add_class::<PyOdeTrajectory>()?;
    m.add_function(wrap_pyfunction!(py_ode_integrate_rk4, m)?)?;
    m.add_function(wrap_pyfunction!(py_ode_integrate_rk45, m)?)?;
    // Phase 17
    m.add_class::<PyDAE>()?;
    m.add_function(wrap_pyfunction!(py_pantelides, m)?)?;
    m.add_function(wrap_pyfunction!(py_panic_boundary_selftest, m)?)?;
    // Phase 18
    m.add_class::<PyPort>()?;
    m.add_class::<PyComponent>()?;
    m.add_class::<PyAcausalSystem>()?;
    m.add_function(wrap_pyfunction!(py_resistor, m)?)?;
    m.add_function(wrap_pyfunction!(py_capacitor, m)?)?;
    m.add_function(wrap_pyfunction!(py_voltage_source, m)?)?;
    m.add_function(wrap_pyfunction!(py_ground, m)?)?;
    // Phase 19
    m.add_class::<PySensitivitySystem>()?;
    m.add_function(wrap_pyfunction!(py_sensitivity_system, m)?)?;
    m.add_function(wrap_pyfunction!(py_adjoint_system, m)?)?;
    // Phase 20
    m.add_class::<PyEvent>()?;
    m.add_class::<PyHybridODE>()?;
    // Phase 21 — JIT
    m.add_function(wrap_pyfunction!(py_compile_expr, m)?)?;
    m.add_function(wrap_pyfunction!(py_eval_expr, m)?)?;
    m.add_function(wrap_pyfunction!(py_jit_is_available, m)?)?;
    m.add_function(wrap_pyfunction!(py_build_features, m)?)?;
    m.add_class::<PyCompiledFn>()?;
    m.add_class::<PyCompiledVecFn>()?;
    m.add_class::<PyCompileCache>()?;
    // Phase 22 — Ball arithmetic
    m.add_class::<PyArbBall>()?;
    m.add_function(wrap_pyfunction!(py_interval_eval, m)?)?;
    // Phase 23 — Parallel simplification
    m.add_function(wrap_pyfunction!(py_simplify_par, m)?)?;
    m.add_function(wrap_pyfunction!(py_simplify_redex, m)?)?;
    m.add_function(wrap_pyfunction!(py_simplify_auto, m)?)?;
    m.add_function(wrap_pyfunction!(py_simplify_strategy, m)?)?;
    // Phase 24 — Horner form
    m.add_function(wrap_pyfunction!(py_horner, m)?)?;
    m.add_function(wrap_pyfunction!(py_emit_c, m)?)?;
    // Transcendental C emission (general DAG walker)
    m.add_function(wrap_pyfunction!(py_emit_c_expr, m)?)?;
    m.add_function(wrap_pyfunction!(py_emit_c_vec, m)?)?;
    // Phase 26 — collect_like_terms
    m.add_function(wrap_pyfunction!(py_collect_like_terms, m)?)?;
    // V3-2 — Pauli / Clifford (non-commutative helpers)
    m.add_function(wrap_pyfunction!(py_simplify_pauli, m)?)?;
    m.add_function(wrap_pyfunction!(py_simplify_clifford_orthogonal, m)?)?;
    // Phase 27 — poly_normal
    m.add_function(wrap_pyfunction!(py_poly_normal, m)?)?;
    // Rational-function cancel/together
    m.add_function(wrap_pyfunction!(py_cancel, m)?)?;
    m.add_function(wrap_pyfunction!(py_factor_expr, m)?)?;
    m.add_function(wrap_pyfunction!(default_pool, m)?)?;
    m.add_function(wrap_pyfunction!(py_into_pool, m)?)?;
    m.add_function(wrap_pyfunction!(py_together, m)?)?;
    // PA-5 — Primitive registry
    m.add_class::<PyPrimitiveRegistry>()?;
    // PA-9 — Piecewise
    m.add_function(wrap_pyfunction!(py_piecewise, m)?)?;
    m.add_function(wrap_pyfunction!(py_satisfiable, m)?)?;
    m.add_function(wrap_pyfunction!(py_forall, m)?)?;
    m.add_function(wrap_pyfunction!(py_exists, m)?)?;
    m.add_function(wrap_pyfunction!(py_decide, m)?)?;
    m.add_function(wrap_pyfunction!(py_cad_project, m)?)?;
    // P1 item 9 — rigorous global bounds (Taylor models / validated numerics)
    m.add_class::<PyEnclosure>()?;
    m.add_class::<PyBoundsSupport>()?;
    m.add_function(wrap_pyfunction!(py_bounds_supported, m)?)?;
    m.add_function(wrap_pyfunction!(py_bound_on_box, m)?)?;
    m.add_function(wrap_pyfunction!(py_verified_integral, m)?)?;
    m.add_function(wrap_pyfunction!(py_verified_no_roots, m)?)?;
    m.add_function(wrap_pyfunction!(py_verified_sign, m)?)?;
    // P1 item 8 — positivity certificates (SOS / Positivstellensatz)
    m.add_class::<PyPositivityCertificate>()?;
    m.add_function(wrap_pyfunction!(py_sos_decompose, m)?)?;
    m.add_function(wrap_pyfunction!(py_prove_nonneg, m)?)?;
    m.add_function(wrap_pyfunction!(py_prove_nonneg_on, m)?)?;
    m.add_function(wrap_pyfunction!(py_cad_lift, m)?)?;
    m.add_function(wrap_pyfunction!(py_routh_hurwitz, m)?)?;
    // V5-1 — Lean 4 certificate exporter
    m.add_function(wrap_pyfunction!(py_to_lean, m)?)?;
    m.add_function(wrap_pyfunction!(py_to_smtlib, m)?)?;
    // V5-2 — StableHLO/XLA bridge
    m.add_function(wrap_pyfunction!(py_to_stablehlo, m)?)?;
    // V5-3 — NVPTX JIT backend
    #[cfg(feature = "cuda")]
    {
        m.add_class::<PyCudaCompiledFn>()?;
        m.add_function(wrap_pyfunction!(py_compile_cuda, m)?)?;
        m.add_function(wrap_pyfunction!(py_cuda_device_count, m)?)?;
    }
    // V5-11 — Gröbner basis / V1-16 — GroebnerBasis.compute
    #[cfg(feature = "groebner")]
    {
        m.add_class::<PyGbPoly>()?;
        m.add_class::<PyGroebnerBasis>()?;
        // M9 — coefficient fields for elimination
        m.add_class::<PyParamGbPoly>()?;
        m.add_class::<PyParamGroebnerBasis>()?;
        m.add_class::<PyRosenfeldGroebnerResult>()?;
        m.add_class::<PyParametricRosenfeldResult>()?;
        m.add_class::<PyDaeIndexReduction>()?;
        m.add_class::<PyPrimaryComponent>()?;
        m.add_class::<PyRegularChain>()?;
        m.add_class::<PyCertifiedSolution>()?;
        m.add_class::<PyDiophantineSolution>()?;
        m.add_function(wrap_pyfunction!(py_solve_numerical, m)?)?;
        m.add_function(wrap_pyfunction!(py_diophantine, m)?)?;
        m.add_function(wrap_pyfunction!(py_pell_classes, m)?)?;
        m.add_function(wrap_pyfunction!(py_solve, m)?)?;
        m.add_function(wrap_pyfunction!(py_solve_side_conditions, m)?)?;
        m.add_function(wrap_pyfunction!(py_solve_proof_status, m)?)?;
        m.add_function(wrap_pyfunction!(py_nsolve, m)?)?;
        m.add_class::<PyNumericRoot>()?;
        m.add_class::<PyRootIsolation>()?;
        m.add_function(wrap_pyfunction!(py_triangularize, m)?)?;
        m.add_function(wrap_pyfunction!(py_primary_decomposition, m)?)?;
        m.add_function(wrap_pyfunction!(py_ideal_radical, m)?)?;
        m.add_function(wrap_pyfunction!(py_rosenfeld_groebner, m)?)?;
        m.add_function(wrap_pyfunction!(py_dae_index_reduce, m)?)?;
        m.add_function(wrap_pyfunction!(py_expr_to_gbpoly, m)?)?;
    }
    // V2-2 — Resultants and subresultant PRS
    m.add_function(wrap_pyfunction!(py_resultant, m)?)?;
    m.add_function(wrap_pyfunction!(py_subresultant_prs, m)?)?;
    // V2-3 — Sparse interpolation and sparse modular GCD
    m.add_function(wrap_pyfunction!(py_sparse_interp_univariate, m)?)?;
    m.add_function(wrap_pyfunction!(py_sparse_interp, m)?)?;
    m.add_function(wrap_pyfunction!(py_gcd_sparse, m)?)?;
    // V2-4 — Real root isolation
    m.add_class::<PyRootInterval>()?;
    m.add_function(wrap_pyfunction!(py_real_roots, m)?)?;
    m.add_function(wrap_pyfunction!(py_root_of, m)?)?;
    m.add_function(wrap_pyfunction!(py_refine_root, m)?)?;
    m.add_function(wrap_pyfunction!(py_factor_univariate_mod_p, m)?)?;
    // V2-6 — Lattice / integer relations
    m.add_function(wrap_pyfunction!(py_lat_lll_reduce_rows, m)?)?;
    m.add_function(wrap_pyfunction!(py_guess_relation, m)?)?;
    // V2-1 — Modular / CRT framework
    m.add_class::<PyMultiPolyFp>()?;
    m.add_function(wrap_pyfunction!(py_modular_reduce, m)?)?;
    m.add_function(wrap_pyfunction!(py_modular_lift_crt, m)?)?;
    m.add_function(wrap_pyfunction!(py_modular_rational_reconstruction, m)?)?;
    m.add_function(wrap_pyfunction!(py_modular_mignotte_bound, m)?)?;
    m.add_function(wrap_pyfunction!(py_modular_select_lucky_prime, m)?)?;
    // V3-1 — Integer number theory
    m.add_class::<PyDirichletChi>()?;
    m.add_function(wrap_pyfunction!(py_nt_isprime, m)?)?;
    m.add_function(wrap_pyfunction!(py_nt_factorint, m)?)?;
    m.add_function(wrap_pyfunction!(py_nt_nextprime, m)?)?;
    m.add_function(wrap_pyfunction!(py_nt_totient, m)?)?;
    m.add_function(wrap_pyfunction!(py_nt_jacobi, m)?)?;
    m.add_function(wrap_pyfunction!(py_nt_nthroot_mod, m)?)?;
    m.add_function(wrap_pyfunction!(py_nt_discrete_log, m)?)?;
    // Plot — SVG and DOT renderers
    m.add_function(wrap_pyfunction!(py_plot_svg, m)?)?;
    m.add_function(wrap_pyfunction!(py_plot_dot, m)?)?;
    // V1-3 — Structured exception hierarchy
    m.add("AlkahestError", m.py().get_type::<PyAlkahestError>())?;
    m.add("ConversionError", m.py().get_type::<PyConversionError>())?;
    m.add("DomainError", m.py().get_type::<PyDomainError>())?;
    m.add("DiffError", m.py().get_type::<PyDiffError>())?;
    m.add("PoolError", m.py().get_type::<PyPoolError>())?;
    m.add("AssumptionError", m.py().get_type::<PyAssumptionError>())?;
    m.add("DepthLimitError", m.py().get_type::<PyDepthLimitError>())?;
    m.add("IntegrationError", m.py().get_type::<PyIntegrationError>())?;
    m.add("SeriesError", m.py().get_type::<PySeriesError>())?;
    m.add("LimitError", m.py().get_type::<PyLimitError>())?;
    m.add("MatrixError", m.py().get_type::<PyMatrixError>())?;
    m.add("EigenError", m.py().get_type::<PyEigenError>())?;
    m.add(
        "LinearAlgebraError",
        m.py().get_type::<PyLinearAlgebraError>(),
    )?;
    m.add("ModularError", m.py().get_type::<PyModularError>())?;
    m.add("OdeError", m.py().get_type::<PyOdeError>())?;
    m.add("DaeError", m.py().get_type::<PyDaeError>())?;
    m.add("JitError", m.py().get_type::<PyJitError>())?;
    m.add("SolverError", m.py().get_type::<PySolverError>())?;
    m.add("HomotopyError", m.py().get_type::<PyHomotopyError>())?;
    m.add("CudaError", m.py().get_type::<PyCudaError>())?;
    m.add("IoError", m.py().get_type::<PyIoError>())?;
    m.add("ParseError", m.py().get_type::<PyParseError>())?;
    m.add("TransformError", m.py().get_type::<PyTransformError>())?;
    m.add("AsymptoticError", m.py().get_type::<PyAsymptoticError>())?;
    m.add("FpsError", m.py().get_type::<PyFpsError>())?;
    m.add("FactorError", m.py().get_type::<PyFactorError>())?;
    m.add("ResultantError", m.py().get_type::<PyResultantError>())?;
    m.add(
        "SparseInterpError",
        m.py().get_type::<PySparseInterpError>(),
    )?;
    m.add("SparseGcdError", m.py().get_type::<PySparseGcdError>())?;
    m.add("RealRootError", m.py().get_type::<PyRealRootError>())?;
    m.add("LatticeError", m.py().get_type::<PyLatticeError>())?;
    m.add("PslqError", m.py().get_type::<PyPslqError>())?;
    m.add("CadError", m.py().get_type::<PyCadError>())?;
    // P1 item 9 — rigorous global bounds (Taylor models / validated numerics)
    m.add("ValidatedError", m.py().get_type::<PyValidatedError>())?;
    // P1 item 8 — positivity certificates (SOS / Positivstellensatz)
    m.add("SosError", m.py().get_type::<PySosError>())?;
    m.add("SumError", m.py().get_type::<PySumError>())?;
    m.add("ProductError", m.py().get_type::<PyProductError>())?;
    // P1 item 7 — creative telescoping / holonomic (D-finite) machinery
    m.add("HolonomicError", m.py().get_type::<PyHolonomicError>())?;
    m.add("ProbabilityError", m.py().get_type::<PyProbabilityError>())?;
    m.add(
        "NumberTheoryError",
        m.py().get_type::<PyNumberTheoryError>(),
    )?;
    m.add(
        "LinearRecurrenceError",
        m.py().get_type::<PyLinearRecurrenceError>(),
    )?;
    m.add("RsolveError", m.py().get_type::<PyRsolveError>())?;
    #[cfg(feature = "groebner")]
    m.add("DiophantineError", m.py().get_type::<PyDiophantineError>())?;
    #[cfg(feature = "groebner")]
    m.add(
        "ParamGroebnerError",
        m.py().get_type::<PyParamGroebnerError>(),
    )?;
    // P1 search plumbing item 4 — budgets, cancellation, determinism
    m.add(
        "BudgetExceededError",
        m.py().get_type::<PyBudgetExceededError>(),
    )?;
    m.add("LogicError", m.py().get_type::<PyLogicError>())?;
    // G10 — n-ary And/Or/Not/Xor/Implies/Equivalent/ITE, normal forms,
    // simplify_logic, BDDs, equivalent, truth_table.
    boolean::register(m)?;
    m.add_function(wrap_pyfunction!(py_push_assumptions, m)?)?;
    m.add_function(wrap_pyfunction!(py_pop_assumptions, m)?)?;
    m.add_function(wrap_pyfunction!(py_push_budget, m)?)?;
    m.add_function(wrap_pyfunction!(py_check_budget, m)?)?;
    m.add_function(wrap_pyfunction!(py_note_context_push, m)?)?;
    m.add_function(wrap_pyfunction!(py_note_context_pop, m)?)?;
    m.add_function(wrap_pyfunction!(py_pop_budget, m)?)?;
    m.add_function(wrap_pyfunction!(py_is_budget_active, m)?)?;
    m.add_function(wrap_pyfunction!(py_budget_seed, m)?)?;
    m.add_function(wrap_pyfunction!(py_budget_bytes_used, m)?)?;
    m.add_function(wrap_pyfunction!(py_gmp_live_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(py_request_cancel, m)?)?;
    m.add_function(wrap_pyfunction!(py_clear_cancel, m)?)?;
    m.add_function(wrap_pyfunction!(py_is_cancelled, m)?)?;
    // V1-15: compile-time flag so Python tests can skip egraph-dependent assertions.
    m.add("HAS_EGRAPH", cfg!(feature = "egraph"))?;
    // `system-gmp`: rug and FLINT share one libgmp, so `gmp_live_bytes()` and
    // `Budget(max_bytes=...)` also see FLINT's bignum allocations. Lets the
    // test that pins this skip on a bundled-GMP (opt-out) build.
    m.add("GMP_SHARED_WITH_FLINT", cfg!(feature = "system-gmp"))?;
    // Whether this extension is an unoptimised (debug-assertions) build, as
    // `maturin develop` without `--release` makes. Lets a throughput test
    // tell "slow because unoptimised" from "slow because regressed".
    m.add("_DEBUG_BUILD", cfg!(debug_assertions))?;
    // P1 search-plumbing item 6: versioned DerivedResult.to_dict/to_json envelope.
    m.add("RESULT_SCHEMA_VERSION", RESULT_SCHEMA_VERSION)?;
    m.add("STEPS_SCHEMA_VERSION", STEPS_SCHEMA_VERSION)?;
    Ok(())
}
