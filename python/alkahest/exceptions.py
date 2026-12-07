"""
Alkahest exception hierarchy.

All native exceptions are registered in the compiled extension module
(``alkahest.alkahest``) as proper PyO3 exception classes carrying ``.code``,
``.remediation``, and ``.span`` attributes.  The Python classes below are
thin wrappers used for ``isinstance`` checks and for raising exceptions
from pure-Python code.

Canonical code ranges — authoritative source is ``alkahest_core::errors::codes::REGISTRY``:

    E-POLY-001 … E-POLY-010    ConversionError (001–007), FactorError (008–010)
    E-DIFF-001 … E-DIFF-004    DiffError  (003-004 = forward-mode variants)
    E-INT-001  … E-INT-005     IntegrationError  (004 = proven non-elementary,
                                 005 = proven divergent — verdicts, not refusals)
    E-MAT-001  … E-MAT-004     MatrixError  (004 = a determinant whose vanishing
                                 could be proven neither way)
    E-LINALG-001 … E-LINALG-011 LinearAlgebraError (subclass of MatrixError;
                                 010 = an undecidable entry, 011 = an e^A that
                                 failed its own check and was withheld)
    E-EIGEN-001 … E-EIGEN-008  EigenError (subclass of MatrixError; 008 = closed-form
                                 eigenvalues that disagreed with det(zI - A))
    E-ODE-001  … E-ODE-045     OdeError  (001-003 construction/lowering,
                                 010-014 dsolve, 020-026 the numeric integrators,
                                 030-034 dsolve_system, 040-045 series_solve — the
                                 last block moved off 020-025 in 3.10, where it
                                 collided with the numeric one)
    E-DAE-001  … E-DAE-005     DaeError (004/005 from the checked Σ-method path)
    E-PDE-001  … E-PDE-049     PdeError (alkahest.experimental PDE layer, milestone
                                 M0; later PDE milestones own 050-099, 100-149, …)
    E-MB-001   … E-MB-010      PairSumError (alkahest.experimental many-body pair
                                 sums over a symbolic particle number N)
    E-HOMOTOPY-002 … E-HOMOTOPY-004 HomotopyError (numerical continuation — V2-14)
    E-SOLVE-010 … E-SOLVE-011  SolverError  (GPU Gröbner)
    E-JIT-001   … E-JIT-006    JitError  (005 = the expression has a free symbol
                                 the input list does not bind; 006 = it applies
                                 a function with no numeric implementation)
    E-LAT-001 … E-LAT-004      LatticeError (LLL reduction)
    E-LAT-005 … E-LAT-014      LatticeGeometryError, a *subclass* of
                                 LatticeError (005-007 Gram matrix
                                 shape/symmetry/definiteness; 008-009 the exact
                                 enumeration refusals; 010-013 theta-series
                                 integrality, vector length, constructor range
                                 and ambient coordinates; 014 an internal
                                 invariant, refused rather than panicked)
    E-PSLQ-001 … E-PSLQ-005    PslqError  (004 = input precision below requested,
                                 005 = the relation is false for the exact rationals
                                 supplied; both raised from Python, so both are absent
                                 from the Rust REGISTRY)
    E-CAD-001                  CadError
    E-ROOT-001 … E-ROOT-002    RealRootError (V2-4 VAS real root isolation)
    E-RES-001 … E-RES-003      ResultantError (V2-2)
    E-INTERP-001 … E-INTERP-004 SparseInterpError (V2-3)
    E-INTERP-010 … E-INTERP-012 SparseGcdError (V2-3 sparse modular GCD)
    E-SUM-001 … E-SUM-003      SumError
    E-LP-001 … E-LP-006        LinprogError (exact LP / MILP; 005 = branch and bound
                                 hit max_nodes, carrying the unproven incumbent;
                                 006 = a certificate failed its check, withheld)
    E-FEX-001 … E-FEX-015      FexError (alkahest.fex, experimental; malformed
                                 templates, opcodes, parameters, points, operators;
                                 009-011 finalize / family / recovery_metric input,
                                 012-014 transforms / controller options / torch
                                 evaluator, raised from Python; 015 malformed PIDE
                                 nonlocal terms, second-order forms or jump laws)
    E-MB-100 … E-MB-106        ManyBodyError (alkahest.experimental antisymmetry,
                                 Slater determinants, Slater–Jastrow evaluator;
                                 malformed input only — an undecidable symmetry
                                 claim is reported as undecided, never raised)
    E-LOGIC-001 … E-LOGIC-006  LogicError (002-006 = the propositional layer:
                                 not propositional, size ceiling, exact
                                 minimum unavailable, bad argument, failed
                                 self-check)
    E-PROD-001 … E-PROD-004    ProductError (V2-22)
    E-REC-001 … E-REC-002      LinearRecurrenceError
    E-RSOLVE-001 … E-RSOLVE-005 RsolveError (V2-18 difference equations)
    E-DIOPH-001 … E-DIOPH-004 DiophantineError (V2-19)
    E-NT-001 … E-NT-005    NumberTheoryError (V3-1 integer number theory)
    E-NT-006               ArithmeticError, a *subclass* of NumberTheoryError
                             (the work cap on the classical arithmetic
                             functions — p(n), Bernoulli, Euler, Stirling and
                             harmonic numbers, Möbius μ, σ_k, sums of squares).
                             Domain and parse failures under those functions
                             still arrive as E-NT-001 / E-NT-002
    E-SERIES-001 … E-SERIES-007 SeriesError  (003 = expansion ran past its work
                                 ceiling / budget before reaching the requested
                                 order; refused rather than returned short.
                                 004 = a coefficient is an indeterminate form,
                                 not a number — a branch point or essential
                                 singularity at the expansion point.
                                 005/006 come from experimental.puiseux_series,
                                 the fractional-exponent sibling of series():
                                 005 = no Puiseux expansion exists at the point
                                 (a logarithm, an essential singularity, or a
                                 ramification index past the verifiable range);
                                 006 = one was computed and then withheld
                                 because its verifier could not confirm it;
                                 007 = series/puiseux_series at an infinite
                                 point with no expansion in 1/x, or a point
                                 that mentions oo without being +-oo)
    E-LIMIT-001 … E-LIMIT-007 LimitError  (006 = the limit turns on the sign of
                                 a free parameter that nothing states; assume
                                 it, or declare the symbol Domain.Positive;
                                 007 = a limit of an undefined function f(t)
                                 not declared continuous=[f(t)])
    E-STABLEHLO-001 … E-STABLEHLO-005 AlkahestError (to_stablehlo refusals:
                                 001 = a function with no exact lowering,
                                 named in the message; 003 = a free symbol
                                 not in the input list)
    E-CUDA-001  … E-CUDA-006   CudaError
    E-IO-001    … E-IO-009     IoError  (formerly PoolPersistError / E-POOL-*)
    E-PARSE-*                  ParseError  (reserved; parser not yet integrated)
    E-DOMAIN-*                 DomainError  (reserved; Python-only pending Rust impl)
    E-CERT-001                 CertificateUnavailableError  (Python-only; certificate ledger)
    E-BUDGET-001 … E-BUDGET-006 BudgetExceededError (P1 search plumbing item 4;
                                 001 wall clock, 002 max_steps, 003 cancelled,
                                 004 memory, 005 address-space ceiling,
                                 006 result larger than the machine / GMP)
    E-VALIDATED-001 … E-VALIDATED-008  ValidatedError (P1 item 9 — validated numerics;
                                 006-008 verified_ode)
    E-SOS-001 … E-SOS-005      SosError (P1 item 8 — positivity certificates)
    E-HOLO-001 … E-HOLO-064    HolonomicError.  One prefix, five engines:
                                 001-008 single-index Zeilberger (P1 item 7) plus
                                 M6 modular / p-adic evaluation (005 = a guessed
                                 recurrence the terms cannot confirm, raised from
                                 Python, so it is absent from the Rust REGISTRY as
                                 E-PSLQ-004 is); 020-024 q-Zeilberger; 040-042
                                 telescope2d / telescope_md; 060-064 the
                                 continuous (Almkvist-Zeilberger) engine, which
                                 has no Python entry point yet
    E-BATCH-001                 (Python-only; alkahest._batch fallback for a
                                 batch_map/batch_map_iter item whose exception carried no
                                 .code of its own — see docs/mdbook/src/batch.md)
    E-ANSATZ-001 … E-ANSATZ-004 AnsatzError (Python-only; P2 item 1 — conjecture generation)
    E-XCHECK-001 … E-XCHECK-004 CrossCheckError (Python-only; P2 item 2 — differential testing)
    E-SMT-001 … E-SMT-004       SmtError (P2 item 3 — SMT/SAT bridge)
    E-TRANSFORM-001 … E-TRANSFORM-103  TransformError (00x Laplace, 01x Fourier,
                                 10x Z; 004 and 013 are refuted hypotheses rather
                                 than table gaps — see the class docstring)
    E-ASYMPT-001 … E-ASYMPT-005  AsymptoticError (asymptotic_expand; 004 = an
                                 expansion the numeric o()-gate could not confirm,
                                 withheld rather than returned)
    E-FPS-001 … E-FPS-007        FpsError (formal power series)
    E-VEC-001 … E-VEC-005        VectorError (vector calculus over an orthogonal
                                 chart; 004 = a chart that could not be *proven*
                                 orthogonal, 005 = a degenerate scale factor)
    E-CTRL-001 … E-CTRL-006      ControlsError (alkahest.controls, raised from
                                 Python; defined in controls.py)
    E-UNIT-001 … E-UNIT-007      UnitError (physical units; 001 = different
                                 dimensions, both named, 003 = an affine °C/°F
                                 in arithmetic, 006 = same dimension but
                                 different units inside one sum)
    E-TENSOR-001 … E-TENSOR-010  TensorError (alkahest.tensor; 009 = an abstract-index
                                 error, raised from Python)
    E-SPECFN-001 … E-SPECFN-009  SpecialFunctionError (orthogonal polynomials,
                                 spherical harmonics, 3j/6j/Clebsch–Gordan,
                                 Bessel/Airy/zeta/polylog; 001 = not an integer
                                 or half-integer, 004 = past the exact-
                                 construction cap, 006 = a pole such as
                                 zeta(1), 007 = non-integer spherical order,
                                 008 = polygamma order not an integer >= 0,
                                 009 = hyper_transform does not apply)
    E-NC-001 … E-NC-007          NcError (noncommutative algebra; 001 = rewriting
                                 did not terminate within max_steps, 003 = a rule
                                 whose left side is not one word, 007 = a vacuum
                                 expectation over non-ladder operators)
    E-QUAT-001 … E-QUAT-003      QuaternionError (002 = the axis of the identity
                                 rotation, which does not exist; 003 = a matrix that
                                 could not be checked to be a proper rotation)
    E-GRP-001 … E-GRP-006        GroupError (permutation groups; 004 = an order that
                                 is exact but a list that is refused)
    E-MATGRP-001 … E-MATGRP-013  MatGroupError (matrix groups over GF(q) from
                                 generators; 006/007 = an orbit or a Schreier–Sims
                                 budget past its cap, refused rather than answered
                                 from an incomplete chain, 008 = an order that is
                                 exact but a list that is refused). Wraps
                                 FiniteFieldError and GroupError, which keep their
                                 own codes
    E-STAB-001 … E-STAB-013      StabilizerError (binary symplectic form, Pauli and
                                 stabilizer codes, CSS codes, matrix groups over
                                 GF(q); 004/005/006 = the generators do not define a
                                 stabilizer code at all, 008 = the exhaustive
                                 distance search past its cap — take
                                 `distance_upper_bound()` and report it as a bound,
                                 013 = a result computed and then withheld)
    E-PROB-001 … E-PROB-006      ProbabilityError (distributions, expectations,
                                 generating functions and information theory;
                                 001 = a numeric parameter outside its constraint,
                                 002 = outside the modelled class (no joint law, a
                                 PGF for a non-lattice variate, a cross-family KL),
                                 003 = an integral the integrator could not close,
                                 004 = a closed form that needs a special function
                                 this library does not implement (incomplete gamma
                                 or beta, erf-inverse, 1F1) or that has none at all,
                                 005 = a closed form that was computed and then
                                 withheld because quadrature could not confirm it,
                                 006 = the quantity does not exist —
                                 a divergent expectation, an MGF outside its
                                 convergence strip, an infinite KL divergence)
    E-DEPTH-001                 DepthLimitError (expression nesting ceiling — see
                                 alkahest_core::kernel::depth; refuses rather than
                                 letting a recursive walk overflow the native stack)
"""

from __future__ import annotations

try:  # The compiled extension imports no Python modules, so this cannot cycle.
    from .alkahest import AlkahestError as _NativeAlkahestError
except ImportError:  # pragma: no cover - pure-Python fallback (no extension)
    _NativeAlkahestError = Exception


class AlkahestError(_NativeAlkahestError):
    """Base class for all alkahest errors.

    Inherits the **native** base class registered by the extension. That is
    load-bearing rather than cosmetic: the Rust engines raise the native
    classes, the pure-Python subsystems (``ansatz``, ``crosscheck``, ``smt``,
    the batch helpers) raise the wrappers below, and before this the two
    hierarchies were disjoint. ``except alkahest.AlkahestError`` — the
    documented way to catch anything this library raises — therefore caught
    the Rust half and silently missed the Python half.

    Subclasses keep their keyword constructors: only the message is forwarded
    to the native base, whose ``__init__`` is ``BaseException``'s and takes
    positional arguments only.

    Attributes
    ----------
    code : str
        Stable diagnostic code, e.g. ``"E-POLY-001"``.
    remediation : str | None
        Human-readable fix suggestion.
    span : tuple[int, int] | None
        Source byte span ``(start, end)``, or ``None``.
    """

    def __init__(
        self,
        message: str,
        code: str = "E-UNKNOWN",
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message)
        self.code = code
        self.remediation = remediation
        self.span = span


class ConversionError(AlkahestError):
    """Expression could not be converted to the requested type (e.g. not polynomial)."""

    def __init__(
        self,
        message: str,
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code="E-POLY-001", remediation=remediation, span=span)


class FactorError(AlkahestError):
    """Polynomial factorization failed."""

    def __init__(
        self,
        message: str,
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code="E-POLY-008", remediation=remediation, span=span)


class DomainError(AlkahestError):
    """A side condition was violated (e.g. division by a known-zero expression)."""

    def __init__(
        self,
        message: str,
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code="E-DOMAIN-001", remediation=remediation, span=span)


class AssumptionError(AlkahestError):
    """An explicit simplification assumption contradicted the current context."""

    def __init__(
        self,
        message: str,
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code="E-SIMPLIFY-001", remediation=remediation, span=span)


class DepthLimitError(AlkahestError):
    """An expression was too deeply nested to walk by recursion.

    Alkahest processes most expressions by structural recursion, and a native
    stack overflow is a ``SIGSEGV`` rather than an exception — it would kill the
    interpreter outright, with no traceback for a caller to log.  Past a
    measured ceiling the operation therefore declines instead, which is
    something ``except Exception`` can actually catch.

    Depth is *nesting*, not size: ``pool.add([t1, ..., t100000])`` has depth 2
    and is fine.  So does the same sum written with repeated ``+`` — ``Add`` and
    ``Mul`` splice nested same-operator children when they are built, so a
    left-associated chain of ``+`` is the very same flat, depth-2 node.  What
    still nests is everything else: ``Pow`` towers, function chains such as
    ``sin(sin(sin(...)))``, and ``Piecewise`` nesting.

    **Which operations raise this is per operation.**  The simplification entry
    points (:func:`~alkahest.simplify` and its variants) do not walk by
    recursion — their traversals are trampolined or iterative — and accept
    input of any depth.  They still raise here for an input that would reach
    the one recursive pass on that path: the assumption-gated e-graph, which
    runs when the expression contains a ``Domain.Positive`` or
    ``Domain.NonZero`` symbol, or when an explicit :class:`~alkahest.Assumptions`
    context is supplied.  Everything else — printing, ``diff``,
    ``symbolic_grad``, ``subs``, the evaluators, the emitters — recurses, and
    raises past the ceiling.

    Rebuilding the expression with less nesting, or splitting the work into
    subexpressions, is the fix.
    """

    def __init__(
        self,
        message: str,
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code="E-DEPTH-001", remediation=remediation, span=span)


class DiffError(AlkahestError):
    """Differentiation failed (e.g. unknown function)."""

    def __init__(
        self,
        message: str,
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code="E-DIFF-001", remediation=remediation, span=span)


class PoolError(AlkahestError):
    """Pool was closed, mismatched, or otherwise invalid."""

    def __init__(
        self,
        message: str,
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code="E-POOL-001", remediation=remediation, span=span)


class IntegrationError(AlkahestError):
    """Symbolic integration failed."""

    def __init__(
        self,
        message: str,
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code="E-INT-001", remediation=remediation, span=span)


class SeriesError(AlkahestError):
    """Symbolic series expansion failed."""

    def __init__(
        self,
        message: str,
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code="E-SERIES-001", remediation=remediation, span=span)


class LimitError(AlkahestError):
    """Symbolic limit computation failed."""

    def __init__(
        self,
        message: str,
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code="E-LIMIT-005", remediation=remediation, span=span)


class SumError(AlkahestError):
    """Symbolic summation failed (not hypergeometric or not Gosper-summable)."""

    def __init__(
        self,
        message: str,
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code="E-SUM-001", remediation=remediation, span=span)


class LogicError(AlkahestError):
    """A propositional-logic operation refused (``E-LOGIC-*``).

    Raised by :func:`alkahest.simplify_logic`, :func:`alkahest.to_cnf`,
    :func:`alkahest.bdd`, :func:`alkahest.equivalent` and friends:

    - ``E-LOGIC-002`` — the input is not a propositional formula over the
      atoms the operation accepts (a quantifier, a non-Boolean term, or a
      propositional counterexample over relations that may be dependent).
    - ``E-LOGIC-003`` — a size ceiling was reached (BDD nodes, normal-form
      terms, SAT decisions, truth-table width); nothing was truncated.
    - ``E-LOGIC-004`` — ``exact=True`` was demanded and a minimum could not be
      certified.
    - ``E-LOGIC-005`` — a malformed argument (``form``, ``method``, ``order``).
    - ``E-LOGIC-006`` — an internal self-check failed; the result was withheld.
    """

    def __init__(
        self,
        message: str,
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code="E-LOGIC-002", remediation=remediation, span=span)


class ValidatedError(AlkahestError):
    """A rigorous bound could not be established, so none is returned.

    Every variant is a refusal, never a guess: an unsupported primitive
    (``E-VALIDATED-001``), a free symbol with no interval (``E-VALIDATED-002``),
    a singularity or branch cut inside the box (``E-VALIDATED-003``), an
    enclosure that overflowed to infinity (``E-VALIDATED-004``), or a malformed
    request (``E-VALIDATED-005``).  :func:`verified_ode` adds a step-size
    underflow near a blow-up or non-Lipschitz point (``E-VALIDATED-006``), an
    enclosure grown too wide to say anything (``E-VALIDATED-007``) and a step
    limit, typically on a stiff problem (``E-VALIDATED-008``).

    Note that running out of *budget* is not an error — that returns a wide but
    still rigorous enclosure with ``budget_exhausted=True``, because a loose
    true bound is useful and a tight false one is not.
    """

    def __init__(
        self,
        message: str,
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code="E-VALIDATED-001", remediation=remediation, span=span)


class SosError(AlkahestError):
    """A positivity question was not answered with a certificate.

    The three outcomes are deliberately distinct, because conflating them
    loses information a search loop needs:

    * ``E-SOS-003`` — the target is *definitely* negative somewhere; the
      message carries a witness point. The claim is false.
    * ``E-SOS-002`` — no certificate of the searched shape at this degree.
      This is **not** a proof that none exists; raise the degree, or fall back
      to the complete (and far more expensive) :func:`alkahest.decide`.
    * ``E-SOS-001`` / ``E-SOS-004`` — the input was not a polynomial in the
      given variables, or the call was malformed.
    """

    def __init__(
        self,
        message: str,
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code="E-SOS-001", remediation=remediation, span=span)


class HolonomicError(AlkahestError):
    """Creative telescoping refused: input outside the proper hypergeometric
    class (``E-HOLO-001``), bounded search exhausted (``E-HOLO-002``), a
    candidate certificate failed exact verification (``E-HOLO-003``), the call
    was malformed (``E-HOLO-004``), or a guessed recurrence is not supported by
    the terms supplied (``E-HOLO-005``).

    M6 added three more, all from modular / ``p``-adic evaluation
    (:class:`alkahest.ModularRecurrence`, :func:`alkahest.binomial_mod`): the
    modulus is not a prime power the backend supports (``E-HOLO-006``), a step
    of the recurrence does not determine its next term as a ``p``-adic integer
    (``E-HOLO-007``), or the working precision the singular steps demand is
    past a machine-word modulus (``E-HOLO-008``).

    A refusal here is informative, not a failure: it says the term is not one
    Zeilberger's algorithm decides at the requested bounds, so a loop can close
    that branch instead of re-attempting it.

    ``E-HOLO-005`` is the one exception to "close that branch". It comes from
    :func:`alkahest.guess_holonomic` and means *the data could not answer* —
    too few terms to test every candidate in bounds, or a fit with no surplus
    equations to confirm it. Recording it as "this sequence has no recurrence"
    closes a branch that was never explored. ``E-HOLO-008`` is the same shape:
    a resource ceiling, not a mathematical verdict.
    """

    def __init__(
        self,
        message: str,
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code="E-HOLO-001", remediation=remediation, span=span)


class ProductError(AlkahestError):
    """Symbolic discrete product failed (unsupported term or factorisation)."""

    def __init__(
        self,
        message: str,
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code="E-PROD-001", remediation=remediation, span=span)


class LinearRecurrenceError(AlkahestError):
    """Linear recurrence solving failed."""

    def __init__(
        self,
        message: str,
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code="E-REC-001", remediation=remediation, span=span)


class RsolveError(AlkahestError):
    """Difference equation / rsolve failed."""

    def __init__(
        self,
        message: str,
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code="E-RSOLVE-001", remediation=remediation, span=span)


class DiophantineError(AlkahestError):
    """Integer Diophantine solving failed (linear / quadratic patterns)."""

    def __init__(
        self,
        message: str,
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code="E-DIOPH-001", remediation=remediation, span=span)


class MatrixError(AlkahestError):
    """Matrix operation failed (dimension mismatch, singular, etc.)."""

    def __init__(
        self,
        message: str,
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code="E-MAT-001", remediation=remediation, span=span)


class EigenError(AlkahestError):
    """Eigen-decomposition failed (unsplit characteristic polynomial, defective matrix, etc.)."""

    def __init__(
        self,
        message: str,
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code="E-EIGEN-001", remediation=remediation, span=span)


class LinearAlgebraError(AlkahestError):
    """Symbolic linear algebra operation failed (nullspace, decompositions, normal forms)."""

    def __init__(
        self,
        message: str,
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code="E-LINALG-001", remediation=remediation, span=span)


class LatticeError(AlkahestError):
    """LLL lattice reduction failed (structure, Lovász parameter, or iteration limit)."""

    def __init__(
        self,
        message: str,
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code="E-LAT-001", remediation=remediation, span=span)


class PslqError(AlkahestError):
    """Integer-relation heuristic failed (input, coefficient bound, or lattice step).

    ``E-PSLQ-004`` is raised when the supplied constants carry less precision
    than the relation found needs, and ``E-PSLQ-005`` when the constants are
    exact rationals and the relation is simply false for them — see
    :func:`alkahest.guess_relation`.
    """

    def __init__(
        self,
        message: str,
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
        code: str = "E-PSLQ-001",
    ):
        super().__init__(message, code=code, remediation=remediation, span=span)


class CadError(AlkahestError):
    """Cylindrical algebraic decomposition / real QE failed."""

    def __init__(
        self,
        message: str,
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code="E-CAD-001", remediation=remediation, span=span)


class RealRootError(AlkahestError):
    """Real root isolation failed (conversion to univariate polynomial, etc.)."""

    def __init__(
        self,
        message: str,
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code="E-ROOT-001", remediation=remediation, span=span)


class ResultantError(AlkahestError):
    """Polynomial resultant or subresultant PRS computation failed."""

    def __init__(
        self,
        message: str,
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code="E-RES-001", remediation=remediation, span=span)


class SparseInterpError(AlkahestError):
    """Sparse modular polynomial interpolation failed."""

    def __init__(
        self,
        message: str,
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code="E-INTERP-001", remediation=remediation, span=span)


class SparseGcdError(AlkahestError):
    """Sparse modular GCD computation failed."""

    def __init__(
        self,
        message: str,
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code="E-INTERP-010", remediation=remediation, span=span)


class OdeError(AlkahestError):
    """An ODE routine did not return a solution (``E-ODE-*``).

    One class for the whole prefix, because the prefix is the subsystem: the
    number says which engine declined and why.

    - ``E-ODE-001`` … ``003`` — construction or lowering
      (:class:`~alkahest.ODE`).
    - ``E-ODE-010`` … ``014`` — :func:`~alkahest.experimental.dsolve`.
      ``013`` is a recognised ODE class whose quadrature did not close, and
      ``014`` a Riccati equation with no particular solution to seed it —
      both strictly more informative than ``010`` ("outside the implemented
      classes"), and ``011`` is a candidate that failed substitution
      verification and is withheld rather than returned.
    - ``E-ODE-020`` … ``026`` — the numeric integrators
      (:func:`~alkahest.experimental.ode_integrate_rk4` and friends).
    - ``E-ODE-030`` … ``034`` —
      :func:`~alkahest.experimental.dsolve_system`.
    - ``E-ODE-040`` … ``045`` —
      :func:`~alkahest.experimental.series_solve` (Frobenius). ``041`` is a
      fact about the equation — an irregular singular point has no Frobenius
      series, so no wider implementation would find one — whereas ``042``
      (irrational indicial roots) is a limit of this solver's rational
      recurrence. These sat on ``020`` … ``025`` before 3.10, where they
      collided with the numeric block above; they had never reached Python at
      all, so the renumbering broke nothing.
    """

    def __init__(
        self,
        message: str,
        code: str = "E-ODE-001",
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code=code, remediation=remediation, span=span)


class TransformError(AlkahestError):
    """An integral or sequence transform did not return a value (``E-TRANSFORM-*``).

    Raised by :func:`~alkahest.experimental.laplace_transform`,
    :func:`~alkahest.experimental.fourier_transform`,
    :func:`~alkahest.experimental.z_transform` and their inverses. One class for
    the whole ``transform`` module, the way :class:`OdeError` is one class for
    the whole of ``E-ODE-*``: the number says which table and which failure, and
    a caller who wants only one of them filters on the code.

    Laplace (``00x``), Fourier (``01x``), Z (``10x``):

    - ``E-TRANSFORM-001`` / ``011`` / ``101`` — no forward rule matched. A
      fact about *this implementation*: these are table-driven, and a wider
      table would close it.
    - ``E-TRANSFORM-002`` / ``102`` — the inverse table does not reach this
      form. Same kind of fact.
    - ``E-TRANSFORM-003`` / ``012`` / ``103`` — the two variables passed are
      the same symbol.
    - ``E-TRANSFORM-004`` — the **unilateral hypothesis is refuted**. The
      Laplace integral runs over ``t >= 0``, so a Heaviside/Dirac edge at
      ``a < 0`` is invisible to it (``L{theta(t+1)} = 1/s``, *not* ``e**s/s``),
      and an advance factor ``e**(+a*s)`` on the inverse is the transform of no
      causal function. Not a gap: there is nothing to find.
    - ``E-TRANSFORM-013`` — the Fourier table entry's **decay hypothesis is
      refuted**. At a non-positive rate the defining integral diverges, and a
      negative Lorentzian amplitude transforms to the opposite sign and the
      opposite direction of growth from the tabulated form.

    The ``004``/``013`` split from the rest is the point of the prefix. A table
    miss says "rewrite the input, or wait for a wider table"; a refuted
    hypothesis says "no implementation will ever answer this". A symbolic
    parameter is never reported as either — it cannot be decided, so it is
    carried as a side condition instead.
    """

    def __init__(
        self,
        message: str,
        code: str = "E-TRANSFORM-001",
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code=code, remediation=remediation, span=span)


class AsymptoticError(AlkahestError):
    """An asymptotic expansion at infinity was not produced (``E-ASYMPT-*``).

    Raised by :func:`~alkahest.experimental.asymptotic_expand`.

    - ``E-ASYMPT-001`` — ``n_terms`` below 1.
    - ``E-ASYMPT-002`` — the ``x = 1/t`` series did not close.
    - ``E-ASYMPT-003`` — a derivative needed for the expansion failed.
    - ``E-ASYMPT-004`` — an expansion **was** computed and then withheld,
      because the numeric ``o()``-gate could not confirm a single term of it at
      large ``x``. Never downgraded to a warning.
    - ``E-ASYMPT-005`` — the scale is outside the implemented rules
      (exp/log hierarchies, Gamma/Stirling); power scales and a single log/exp
      peel are what this covers.
    """

    def __init__(
        self,
        message: str,
        code: str = "E-ASYMPT-001",
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code=code, remediation=remediation, span=span)


class FpsError(AlkahestError):
    """A formal-power-series operation refused (``E-FPS-*``).

    Raised by :class:`~alkahest.experimental.Fps`.

    ``E-FPS-001`` and ``002`` are the same mathematical fact reached two ways:
    the object has a pole at the origin, so it is a Laurent series and not a
    formal *power* series. ``004``/``005``/``006`` are the constant-term
    hypotheses the operations need to be well defined at all — ``f(0) = 0``
    for composition/``exp``/reversion, ``f(0) = 1`` for ``log`` and the default
    n-th root, ``f(0) != 0`` for the inverse — and each carries the rewrite
    that removes the obstruction in its ``.remediation``. ``003`` and ``007``
    are the implementation's limits: exact rational coefficients only, and an
    underlying Taylor expansion that has to close.
    """

    def __init__(
        self,
        message: str,
        code: str = "E-FPS-001",
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code=code, remediation=remediation, span=span)


class DaeError(AlkahestError):
    """DAE structural analysis failed."""

    def __init__(
        self,
        message: str,
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code="E-DAE-001", remediation=remediation, span=span)


class JitError(AlkahestError):
    """JIT compilation failed."""

    def __init__(
        self,
        message: str,
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code="E-JIT-001", remediation=remediation, span=span)


class SolverError(AlkahestError):
    """Polynomial system solver failed."""

    def __init__(
        self,
        message: str,
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code="E-SOLVE-001", remediation=remediation, span=span)


class CudaError(AlkahestError):
    """NVPTX / CUDA compilation or launch failed."""

    def __init__(
        self,
        message: str,
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code="E-CUDA-001", remediation=remediation, span=span)


class IoError(AlkahestError):
    """Checkpoint / restore I/O error (formerly PoolPersistError, E-POOL-* codes)."""

    def __init__(
        self,
        message: str,
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code="E-IO-001", remediation=remediation, span=span)


class NumberTheoryError(AlkahestError):
    """Integer number-theory primitive failed (parity, modulus, or unsolvable congruence)."""

    def __init__(
        self,
        message: str,
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code="E-NT-001", remediation=remediation, span=span)


class CertificateUnavailableError(AlkahestError):
    """A Lean certificate was required but the emitter withheld one.

    Raised by :func:`alkahest.require_certificate` and by any derivation-producing
    call made under ``with alkahest.context(require_certificate=True)``. The
    computation itself succeeded — what is missing is the machine-checkable
    evidence, so this is a *policy* failure, not a mathematical one.

    ``.remediation`` names the blocking rewrite rules where they can be
    identified. :func:`alkahest.certificate_coverage` tabulates which shapes
    certify.
    """

    def __init__(
        self,
        message: str,
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code="E-CERT-001", remediation=remediation, span=span)


class BudgetExceededError(AlkahestError):
    """A :class:`~alkahest.Budget` was exceeded, or cancellation was requested.

    Raised by heavy engines (:func:`alkahest.integrate` today) at a
    cooperative checkpoint inside the Rust kernel — see
    ``alkahest_core::budget`` and :mod:`alkahest._budget`. A fine, expected
    answer for a fan-out search loop, not a crash: ``.code`` distinguishes
    the three causes:

    - ``E-BUDGET-001`` — the active budget's wall-clock limit elapsed.
    - ``E-BUDGET-002`` — the active budget's step counter exceeded ``max_steps``.
    - ``E-BUDGET-003`` — :func:`alkahest.request_cancel` was called and not
      yet cleared.
    """

    def __init__(
        self,
        message: str,
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code="E-BUDGET-001", remediation=remediation, span=span)


class HomotopyError(AlkahestError):
    """Numerical polynomial continuation failed (V2-14 homotopy solver).

    The native class is registered by the extension as ``PyHomotopyError``;
    this is the Python-side wrapper used for ``isinstance`` checks, and its
    absence is what ``scripts/check_error_codes.py`` was reporting.

    - ``E-HOMOTOPY-002`` — the start system has too few paths for the target.
    - ``E-HOMOTOPY-003`` — path tracking failed for a random gamma.
    - ``E-HOMOTOPY-004`` — the tracker exhausted its step budget.
    """

    def __init__(
        self,
        message: str,
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code="E-HOMOTOPY-002", remediation=remediation, span=span)


class ModularError(AlkahestError):
    """A modular / CRT reconstruction step failed (``E-MOD-001`` … ``E-MOD-004``).

    As with :class:`HomotopyError`, the native class exists as ``PyModularError``
    and this wrapper is what makes it catchable by name from Python.
    """

    def __init__(
        self,
        message: str,
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code="E-MOD-001", remediation=remediation, span=span)


class ParamGroebnerError(AlkahestError):
    """A Gröbner basis over ``Q(params)`` refused or was called wrongly (M9).

    Raised by :class:`~alkahest.experimental.ParametricGroebnerBasis` and by
    ``GroebnerBasis.compute(..., params=[...])``.  The native class exists as
    ``PyParamGroebnerError``; this wrapper is what makes it catchable by name.

    - ``E-PARAMGB-001`` — no generators were supplied.
    - ``E-PARAMGB-002`` — the generators disagree on the variable/parameter
      lists.
    - ``E-PARAMGB-003`` — a specialisation was given the wrong number of values.
    - ``E-PARAMGB-004`` — **a result, not a malfunction.** The requested
      parameter point is on the degeneracy locus: one of the conditions the
      basis assumed vanishes there, so the generic basis says nothing about it.
      Read ``ParametricGroebnerBasis.conditions()`` to see which hypersurfaces
      those are, or compute over ℚ directly at that point.
    """

    def __init__(
        self,
        message: str,
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code="E-PARAMGB-004", remediation=remediation, span=span)


class AnsatzError(AlkahestError):
    """An ansatz family could not be built, or could not be fitted.

    Raised by :mod:`alkahest.ansatz` (P2 item 1 — conjecture generation).
    ``.code`` distinguishes the causes, and note that only the first two are
    "you called it wrong"; the others are *results*:

    - ``E-ANSATZ-001`` — a coefficient symbol name collides with a symbol
      already interned in the pool, so the fit would silently solve for the
      wrong thing.
    - ``E-ANSATZ-002`` — the requested family exceeds ``max_terms``.
      ``C(n+d, d)`` grows fast; refusing beats materialising it.
    - ``E-ANSATZ-003`` — the constraints are inconsistent: **no member of this
      family satisfies them**. For a search loop this is a positive result — a
      closed branch — not a malfunction.
    - ``E-ANSATZ-004`` — the residual is nonlinear in the unknowns and the
      escalation path (:func:`alkahest.solve`) needs a ``groebner`` build,
      which this one is not.
    """

    def __init__(
        self,
        message: str,
        code: str = "E-ANSATZ-001",
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code=code, remediation=remediation, span=span)


class CrossCheckError(AlkahestError):
    """A cross-CAS differential check could not be *posed*, so it was refused.

    Raised by :mod:`alkahest.crosscheck` (P2 item 2). A refusal here always
    beats a guess: a divergence is only informative if both systems were asked
    the same question, and a best-effort translation manufactures false
    divergences, which are worse than no signal at all.

    - ``E-XCHECK-001`` — the expression contains a node (or an active
      assumption) with no faithful mapping into the oracle's language.
    - ``E-XCHECK-002`` — no oracle is installed. Never reported as agreement;
      see :func:`alkahest.crosscheck.oracles`.
    - ``E-XCHECK-003`` — the operation has no defined comparison rung. A caller
      error, raised before any oracle is consulted.
    - ``E-XCHECK-004`` — the oracle itself declined: it has no implementation
      for the operation, raised, or returned an unevaluated form. An
      environmental outcome rather than a caller error, and **not** a
      divergence — comparing against a refusal would fabricate one.
    """

    def __init__(
        self,
        message: str,
        code: str = "E-XCHECK-001",
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code=code, remediation=remediation, span=span)


class NumericPdeError(AlkahestError):
    """Symbolic discretisation or scheme analysis was refused.

    Raised by :mod:`alkahest.experimental.numeric_pde` (PDE milestone M7a:
    finite-difference weights, stencils, spectral matrices, von Neumann and
    modified-equation analysis). The ``E-PDE-350 … E-PDE-399`` block is
    reserved for this layer; the codes are raised from Python only.

    - ``E-PDE-350`` — malformed stencil: repeated offsets, too few points for
      the derivative order, a negative order, or an unknown stencil name.
    - ``E-PDE-351`` — a coefficient is not exact or not a (Laurent)
      polynomial in the declared symbols (a float, ``sin(r)``, ``1/(1+r)``).
    - ``E-PDE-352`` — a scheme expression is not a linear combination of
      grid values ``u(n + l, j + k)`` with integer shifts.
    - ``E-PDE-353`` — the analysis supports one space dimension only, or a
      scheme with no time level.
    - ``E-PDE-354`` — the scheme is inconsistent: it does not preserve
      constant states (``Σ a_{l,k} ≠ 0``), so no modified equation exists.
    - ``E-PDE-355`` — the principal amplification root is not simple at
      ``θ = 0`` (``∂Φ/∂g (1, 0) = 0``).
    - ``E-PDE-356`` — the leading time level vanishes identically, so the
      scheme does not determine the new level.
    - ``E-PDE-357`` — an invalid spectral-matrix request (``N`` too small,
      unsupported derivative order).
    - ``E-PDE-358`` — kernel generation failed (no JIT, or an expression
      with a free symbol the kernel does not bind).

    Method of lines (:func:`~alkahest.experimental.method_of_lines`, M7b):

    - ``E-PDE-359`` — unsupported problem: no domain, not 1–3 intervals, no
      single time variable, or symbolic bounds.
    - ``E-PDE-360`` — an equation cannot be solved for one highest time
      derivative (nonlinear in it, two unknowns' derivatives, order > 2), or
      the system is not square.
    - ``E-PDE-361`` — invalid grid (too few points, nodes not increasing or
      not spanning the interval, grid too coarse for the stencil).
    - ``E-PDE-362`` — a boundary condition that is not on one face (or a
      periodicity pair), involves no unknown, fixes the time argument,
      over-determines a face, or conflicts with periodicity.
    - ``E-PDE-363`` — a boundary condition cannot be eliminated (nonlinear
      in the boundary value, tangential derivatives); use
      ``bc_mode="algebraic"``.
    - ``E-PDE-364`` — a missing or malformed initial condition.
    - ``E-PDE-365`` — an invalid option (scheme, order, ``bc_mode``,
      Fourier without periodicity, WENO on a stretched grid, ...).
    - ``E-PDE-366`` — free symbols without values (pass ``params=``).
    - ``E-PDE-367`` — building or compiling the native program failed.
    - ``E-PDE-368`` — the time integration failed.
    - ``E-PDE-369`` — a DAE given to a method that cannot integrate it, or
      boundary constraints of differentiation index > 1.
    - ``E-PDE-370`` — export needs JAX, or a kernel has no JAX translation.
    - ``E-PDE-371`` — a SciPy-backed method or format without SciPy.
    - ``E-PDE-372`` — invalid integration arguments.
    - ``E-PDE-373`` — ``scheme="weno5_fv"``: a flux that is missing, not a
      function of the unknowns, or leaves a first derivative of its equation
      along a direction the flux covers (``g + div F`` is simplified and
      checked); a non-numeric or negative ``wave_speed`` for global
      Lax–Friedrichs splitting.
    """

    def __init__(
        self,
        message: str,
        code: str = "E-PDE-350",
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code=code, remediation=remediation, span=span)


class SmtError(AlkahestError):
    """An SMT-LIB export, solver invocation, or model lift failed.

    Raised by :mod:`alkahest.smt` (P2 item 3).

    - ``E-SMT-001`` — no solver binary was found. Reported as a refusal rather
      than a silent fallback to :func:`alkahest.satisfiable`, which decides only
      the propositional and single-real-variable fragments and would answer
      ``None`` here — looking like the solver had run and found nothing.
    - ``E-SMT-002`` — the formula is outside the supported SMT-LIB fragment;
      check :func:`alkahest.smt.supported` first.
    - ``E-SMT-003`` — the model contains a value (an ``root-obj`` algebraic
      number) that cannot yet be lifted **exactly**. Refused rather than
      truncated to a float: a float witness recorded as an exact one is the
      silent-error shape this whole subsystem exists to avoid.
    - ``E-SMT-004`` — a returned model failed back-substitution. The bridge or
      the solver is broken; this must never be downgraded to a warning.
    """

    def __init__(
        self,
        message: str,
        code: str = "E-SMT-001",
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code=code, remediation=remediation, span=span)


class ParseError(AlkahestError):
    """Malformed expression text, with the source span (``.span``) of the fault.

    ``E-PARSE-001`` lexical (an unexpected character, a malformed or
    out-of-range number literal), ``E-PARSE-002`` syntactic (including
    division by the literal ``0``), ``E-PARSE-003`` unknown function,
    ``E-PARSE-004`` nesting deeper than the parser's limit (the same ceiling as
    ``E-DEPTH-001``).  Every malformed input to :func:`alkahest.parse` raises
    this — never ``RecursionError``, ``ValueError`` or ``ZeroDivisionError``.
    """

    def __init__(
        self,
        message: str,
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
        code: str = "E-PARSE-001",
    ):
        super().__init__(message, code=code, remediation=remediation, span=span)


class VectorError(AlkahestError):
    """Vector calculus over an orthogonal chart refused (``E-VEC-001`` … ``E-VEC-005``).

    ``E-VEC-004`` is the one to read twice: the chart handed to
    :meth:`alkahest.experimental.Coordinates.from_embedding` was not shown to be
    orthogonal, and every ``grad``/``div``/``curl``/``∇²`` formula in that module
    assumes it is. On a skew chart they still evaluate — to an expression that
    looks like a divergence and is not one — so an *undecided* inner product is a
    refusal rather than an assumption.
    """

    def __init__(
        self,
        message: str,
        code: str = "E-VEC-001",
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code=code, remediation=remediation, span=span)


class QuaternionError(AlkahestError):
    """A quaternion operation refused (``E-QUAT-001`` … ``E-QUAT-003``).

    ``E-QUAT-002`` is a refusal by design: the identity rotation has no axis,
    because *every* unit vector is one. Returning the conventional ``(0, 0, 1)``
    would be a stated answer to a question with no answer.
    """

    def __init__(
        self,
        message: str,
        code: str = "E-QUAT-001",
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code=code, remediation=remediation, span=span)


class GroupError(AlkahestError):
    """A permutation-group operation refused (``E-GRP-001`` … ``E-GRP-006``).

    Raised by the :mod:`alkahest.experimental` permutation-group surface. Two
    of the six are worth reading before the first call:

    - ``E-GRP-003`` — points are **0-based**. Group-theory literature, GAP and
      the ATLAS all number points from 1, so a generator transcribed by hand is
      the likeliest way to get a wrong answer here;
      ``Permutation.from_cycles_one_based`` exists so that a cycle copied out of
      a paper can be typed in unchanged.
    - ``E-GRP-004`` — the group is too large to list element by element. Its
      order is still exact and still available from ``order()``; it is the
      *list* that is refused, and the two must not be confused.
    """

    def __init__(
        self,
        message: str,
        code: str = "E-GRP-001",
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code=code, remediation=remediation, span=span)


class MatGroupError(AlkahestError):
    """A matrix-group operation refused (``E-MATGRP-001`` … ``E-MATGRP-013``).

    Raised by :class:`alkahest.experimental.MatGroup` — matrix groups over
    GF(q) built from arbitrary generators, with order and membership from a
    Schreier–Sims base and strong generating set. It also *wraps*
    ``FiniteFieldError`` and ``GroupError``: a refusal raised inside the GF(q)
    or permutation layer keeps its own ``E-GFQ-*`` / ``E-GRP-*`` code rather
    than acquiring a second identity.

    Four of the thirteen are the ones to branch on:

    - ``E-MATGRP-007`` — Schreier–Sims exhausted its work budget. This is a
      **refusal, not a partial answer**: a chain missing a level reports the
      product of the orbits it did build, which is a proper *divisor* of
      ``|G|`` and indistinguishable from the correct order of a smaller group.
      Raise the budget with ``MatGroup.with_budget`` if the group really is
      this large.
    - ``E-MATGRP-006`` — a basic orbit passed its cap. Because an orbit on
      vectors is bounded by ``q**d - 1``, this caps ``q**d`` and **not**
      ``|G|``: ``GL(4, 8)``, of order about ``2 * 10**14``, is fine because its
      orbit is ``8**4 - 1 = 4095`` points, while the far smaller ``GL(2, 4096)``
      is not. Being inside this cap is necessary and not sufficient —
      ``GL(12, 2)`` has a 4095-point orbit and still refuses, with
      ``E-MATGRP-007``. The projective action has orbits ``q - 1`` times
      smaller.
    - ``E-MATGRP-008`` — the group is too large to list element by element.
      ``order()`` is still exact; it is the *list* that is refused.
    - ``E-MATGRP-002`` — a degree mismatch. Vectors here are ``1 x d``
      **rows**, because the action is ``v -> v @ M``; a ``d x 1`` column is
      this error and not a silent transpose.
    """

    def __init__(
        self,
        message: str,
        code: str = "E-MATGRP-001",
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code=code, remediation=remediation, span=span)


class StabilizerError(AlkahestError):
    """A symplectic, Pauli, stabilizer-code or matrix-group operation refused
    (``E-STAB-001`` … ``E-STAB-013``).

    Raised by the :mod:`alkahest.experimental` stabilizer surface. The thirteen
    codes fall into three groups that call for three different next steps, and
    collapsing them would send a caller looking for a bigger machine when the
    input simply is not a stabilizer code:

    - **Structural** — ``E-STAB-004`` (two generators anticommute),
      ``E-STAB-005`` (``H_X @ H_Z.T != 0``, the CSS condition) and
      ``E-STAB-006`` (a product of the generators is ``-I``, so the stabilized
      subspace is ``{0}``). These say the generators do not define a stabilizer
      code at all. Before rewriting them, check the ``(x | z)`` layout: a
      ``(z | x)`` transcription commutes perfectly well, for a different code.
    - **About the question** — ``E-STAB-007``, an ``[[n, 0]]`` code, which has
      no ``N(S) \\ S`` and therefore no minimum distance; and ``E-STAB-008``,
      the exhaustive distance search past its cap. Minimum distance is
      ``NP``-hard and nothing here approximates it. What is on offer instead is
      ``distance_upper_bound()``, which returns a ``Distance`` with
      ``exact == False`` — a different object, so a bound cannot be stored in a
      field that is read as a distance.
    - **Withheld** — ``E-STAB-013``, a result that was computed, failed its own
      invariant (logical operators that do not commute with the stabilizer, a
      centralizer of the wrong dimension) and was withheld rather than
      returned. That is a bug in alkahest, not in the input; please report it.

    A failure that came out of the GF(q) linear-algebra layer keeps its own
    ``E-GFQ-NNN`` code rather than being relabelled at the boundary, so
    ``except FiniteFieldError`` still catches a singular matrix even when the
    call that produced it was ``CssCode(...)``.
    """

    def __init__(
        self,
        message: str,
        code: str = "E-STAB-001",
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code=code, remediation=remediation, span=span)


class ProbabilityError(AlkahestError):
    """A probability query did not return a value (``E-PROB-*``).

    Raised by the :mod:`alkahest.experimental` distribution surface. The six
    codes are kept apart because they call for four different next steps, and
    collapsing them would send a caller looking for a better integrator when
    the integral simply diverges:

    - ``E-PROB-001`` — a parameter is a *number* that violates the
      distribution's own constraint (``sigma <= 0``, ``a >= b``,
      ``p`` outside ``[0, 1]``, a non-literal ``n`` for ``Binomial``). A
      **symbolic** parameter is never reported here: it cannot be decided, so
      it is carried as a side condition on
      :meth:`~alkahest.experimental.Distribution.constraints` instead.
    - ``E-PROB-002`` — the query is outside the supported shape: a
      non-polynomial ``f`` over a countably infinite discrete support, a
      non-affine argument to :func:`~alkahest.experimental.expectation_affine`,
      a moment order past the range the verifier can still fail on.
    - ``E-PROB-003`` — the reduction integral was built and the symbolic
      integrator declined it. The message names the integral.
    - ``E-PROB-004`` — there is no closed form inside this library's primitive
      set: the ``Gamma`` CDF at a non-integer shape needs the incomplete gamma,
      the ``Beta`` CDF needs the incomplete beta, the normal quantile needs
      ``erf**-1``, the ``Beta`` characteristic function needs ``1F1`` — and the
      log-normal characteristic function has no closed form at all.
    - ``E-PROB-005`` — a closed form **was** computed and then **withheld**,
      because quadrature of its own defining integral could not confirm it.
      Never downgraded to a warning: a caller cannot tell a checked value from
      an unchecked one once it is in their hands.
    - ``E-PROB-006`` — the defining integral does not converge, so the quantity
      does not exist. The formal symbolic answer for a divergent expectation is
      typically a clean, plausible, wrong number, which is why the convergence
      check runs *before* the symbolic work rather than after.
    """

    def __init__(
        self,
        message: str,
        code: str = "E-PROB-001",
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code=code, remediation=remediation, span=span)


class FpGroupError(AlkahestError):
    """A finitely-presented-group operation refused (``E-FPGRP-001`` …
    ``E-FPGRP-014``).

    Raised by the :mod:`alkahest.experimental` ``FpGroup`` surface. Two of them
    are **different facts and must not be confused**, which is the reason they
    have different codes:

    - ``E-FPGRP-004`` — Todd–Coxeter coset enumeration hit its cap. The word
      problem for finitely presented groups is undecidable, so this says only
      *"I did not finish"*. It is **not** a claim that the group is infinite,
      and not a claim that it is finite. Raise ``max_cosets``, or ask
      ``abelian_invariants()``, which always terminates.
    - ``E-FPGRP-005`` — the group **is** infinite, proved: its abelianisation
      ``G/[G, G]`` has an infinite cyclic factor, and that is a Smith normal
      form, not a search. Raising the cap will not change it.

    ``FpGroup(["a", "b"], ["a^2", "b^3", "(a*b)^7"])`` is the ``(2,3,7)``
    triangle group — infinite, with a *trivial* abelianisation — so it lands on
    ``E-FPGRP-004`` and not on ``E-FPGRP-005``. Branch on ``.code``.

    The rest: ``001``–``003`` are malformed words, alphabets and relator syntax;
    ``006``–``007`` an out-of-range coset cap or coset number (cosets are
    **0-based**, and coset 0 is the subgroup ``H``); ``008``–``009`` the
    cohomology's degree and size limits; ``010`` a malformed module; ``011`` an
    "action" that is not one, because some relator does not act as the identity
    on ``M`` — refused rather than used; ``012`` an internal invariant, reported
    rather than panicked because these run under a PyO3 boundary.
    """

    def __init__(
        self,
        message: str,
        code: str = "E-FPGRP-001",
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code=code, remediation=remediation, span=span)


class PairSumError(AlkahestError):
    """The many-body pair-sum layer refused (``E-MB-001`` … ``E-MB-049``).

    Raised by :mod:`alkahest.experimental`'s symbolic-``N`` surface —
    ``pair_sum`` / ``pair_product`` / ``Prod``, ``many_body_*``,
    ``local_laplacian`` and ``verify_many_body`` — for an expression outside
    the fragment it decides (``E-MB-003``), an ordered pair sum whose summand
    is not exchange-symmetric (``E-MB-004``), a singular diagonal
    (``E-MB-005``) or a wavefunction that is not a product form
    (``E-MB-006``).  A refusal, never an approximation.  The extension raises
    its native ``alkahest.experimental.PairSumError``; this class is for
    ``isinstance`` checks and pure-Python code.
    """

    def __init__(
        self,
        message: str,
        code: str = "E-MB-001",
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code=code, remediation=remediation, span=span)


class PdeError(AlkahestError):
    """The PDE foundation layer refused (``E-PDE-001`` … ``E-PDE-049``).

    Raised by :mod:`alkahest.experimental`'s PDE surface — unknowns and the jet
    space, problem objects, ``classify_pde``, ``verify_pde_solution``, the
    ``Sum`` / ``Indexed`` / ``RootOfFamily`` heads and transforms of unknowns.
    The extension raises its native ``alkahest.experimental.PdeError``; this
    class is for ``isinstance`` checks and pure-Python code, like the other
    wrappers here.  ``E-PDE-031`` (a ``RootOfFamily`` root that could not be
    certified) is a refusal, never a guess.  Later PDE milestones own
    ``E-PDE-050`` and up.
    """

    def __init__(
        self,
        message: str,
        code: str = "E-PDE-001",
        remediation: str | None = None,
        span: tuple[int, int] | None = None,
    ):
        super().__init__(message, code=code, remediation=remediation, span=span)


# ---------------------------------------------------------------------------
# Native-only classes
# ---------------------------------------------------------------------------
# These are raised only by the extension, and no pure-Python code needs a
# keyword-constructor wrapper for them. A hand-written wrapper here would be a
# *different* class from the one the extension raises, so that
# ``except alkahest.exceptions.FexError`` would miss a native raise. Instead the
# native class itself is bound, so ``alkahest.exceptions.FexError is
# alkahest.FexError``. ``scripts/check_error_codes.py`` reads this tuple.
# (``ArithmeticError`` is left out on purpose: binding it here would shadow the
# builtin for anyone who star-imports this module.)
_NATIVE_REEXPORTS = (
    "CharacterError",
    "CodingError",
    "FexError",
    "FiniteFieldError",
    "FunctionFieldError",
    "LatticeGeometryError",
    "LinprogError",
    "ManyBodyError",
    "NcError",
    "NumberFieldError",
    "SpecialFunctionError",
    "TensorError",
    "ThetaError",
    "UnitError",
)


def _bind_native_reexports() -> None:
    try:
        from . import alkahest as native
    except ImportError:  # pragma: no cover - pure-Python fallback (no extension)
        return
    for name in _NATIVE_REEXPORTS:
        cls = getattr(native, name, None)
        if cls is not None:
            globals()[name] = cls


_bind_native_reexports()
del _bind_native_reexports
