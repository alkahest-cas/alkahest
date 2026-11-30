"""V2-21: Pratt recursive-descent expression parser."""

from __future__ import annotations

import functools as _functools
import re

from .alkahest import Expr as _Expr
from .alkahest import PoolError as _PoolError
from .exceptions import ParseError

# Deepest grammatical nesting the parser accepts: parentheses, prefix signs,
# right-associated powers and function arguments each add one level.  Equal
# to the Rust parser's ``MAX_PARSE_DEPTH`` (itself ``MAX_EXPR_DEPTH``, the
# ceiling behind ``E-DEPTH-001``): text one parser reads, the other reads too,
# and anything deeper would be refused by the kernel's depth guard anyway.
_MAX_PARSE_DEPTH = 2048


class _DivisionByZeroParseError(ParseError, ZeroDivisionError):
    """``a / 0`` in the source: a ``ParseError`` (``E-PARSE-002``, with the
    span of the ``/``) that is still the ``ZeroDivisionError`` ``parse``
    raised before, so existing ``except ZeroDivisionError`` handlers keep
    working."""


# ---------------------------------------------------------------------------
# Token kinds
# ---------------------------------------------------------------------------

_TK_NUM = "num"
_TK_IDENT = "ident"
_TK_EOF = "eof"

# Operator tokens use their literal text as the kind: "+" "-" "*" "/" "^" "**" "(" ")" ","

# ---------------------------------------------------------------------------
# Binding powers (Pratt precedence)
# ---------------------------------------------------------------------------

_BP_ADD = 10  # +  -  (infix, left-associative)
_BP_MUL = 20  # *  /  (infix, left-associative)
_BP_POW = 30  # ^  ** (infix, right-associative — led calls expr(BP_POW - 1))
_BP_UNARY = 25  # unary -/+  (between MUL and POW so that -x^2 = -(x^2))

_INFIX_BP: dict[str, int] = {
    "+": _BP_ADD,
    "-": _BP_ADD,
    "*": _BP_MUL,
    "/": _BP_MUL,
    "^": _BP_POW,
    "**": _BP_POW,
}


# ---------------------------------------------------------------------------
# Unary minus on a literal
# ---------------------------------------------------------------------------


def _negate_literal(pool, operand):
    """The negation of `operand` if it is an exact numeric literal, else None.

    Prefix ``-`` is otherwise ``Expr.__neg__``, i.e. ``(-1) * operand``, which
    for a literal operand leaves an unevaluated product in the pool: ``x^(-1)``
    used to build ``x^(1 * -1)`` while ``1/x`` built ``x^(-1)``.  The two are
    the same function, but every structural detector that reads an exponent by
    matching on an integer node saw only the second, so the *spelling* of an
    integrand decided its route through the integrator.

    Scope is deliberately just integers and rationals, and no arithmetic is
    evaluated — ``-(2+3)`` keeps its tree.  Mirrors ``negate_literal`` in
    ``alkahest-core/src/parse.rs``; keep the two in step.

    ``(-1) * literal`` stays reachable through the builder API (``-expr``,
    ``pool.mul([pool.integer(-1), pool.integer(1)])``), so the detectors keep
    their own normalising view of an integer exponent.  This is the first of
    two layers, not a replacement for the second.
    """
    node = operand._node_exact()
    if node[0] == "integer":
        return pool.integer(-node[1])
    if node[0] == "rational":
        return pool.rational(-node[1], node[2])
    return None


# ---------------------------------------------------------------------------
# Known math functions (one or two arguments)
# ---------------------------------------------------------------------------

_FUNC_NAMES = frozenset(
    {
        "sin",
        "cos",
        "tan",
        "sinh",
        "cosh",
        "tanh",
        "asin",
        "acos",
        "atan",
        "asinh",
        "acosh",
        "atanh",
        "atan2",
        "exp",
        "log",
        "sqrt",
        "abs",
        "sign",
        "floor",
        "ceil",
        "round",
        "erf",
        "erfc",
        "erfi",
        "gamma",
        "lambert_w",
        "lambert_wm1",
        "digamma",
        "bessel_j0",
        "bessel_j1",
        "EllipticK",
        "EllipticE",
        "EllipticF",
        "EllipticPi",
        "JacobiSN",
        "JacobiCN",
        "JacobiDN",
        "JacobiAmplitude",
        "WeierstrassP",
        "WeierstrassPPrime",
        # The non-elementary output basis (3.10.0).  Without these the
        # integrator can emit an antiderivative that neither parser can read
        # back, so ``parse(str(integrate(f)))`` is not a round trip.  Mirrors
        # ``KNOWN_FUNCS`` in ``alkahest-core/src/parse.rs``.
        "Ei",
        "li",
        "Si",
        "Ci",
        "Shi",
        "Chi",
        "fresnels",
        "fresnelc",
        "dilog",
        "trigamma",
        # Orthogonal polynomials (G11a).  Read back as the unevaluated node,
        # like the Rust parser; mirrors ``KNOWN_FUNCS`` there.
        "legendre_p",
        "assoc_legendre_p",
        "hermite_h",
        "hermite_he",
        "laguerre_l",
        "assoc_laguerre_l",
        "chebyshev_t",
        "chebyshev_u",
        "gegenbauer_c",
        "jacobi_p",
        # Bessel, Airy, zeta, polylog (G11b), read back as the node.
        "bessel_j",
        "bessel_y",
        "bessel_i",
        "bessel_k",
        "spherical_jn",
        "spherical_yn",
        "airy_ai",
        "airy_bi",
        "airy_ai_prime",
        "airy_bi_prime",
        "zeta",
        "hurwitz_zeta",
        "polylog",
        # Polygamma and hypergeometric pFq (G11c), read back as the node.
        "polygamma",
        "hyper",
        # F24: zeta'(s) and the Hankel pair, read back as the node.
        "zeta_prime",
        "zeta_deriv",
        "hankel1",
        "hankel2",
        # Beta and incomplete gamma (F11), read back as the node.
        "beta",
        "uppergamma",
        "lowergamma",
        # F25: the log-gamma function.
        "loggamma",
        # Reciprocal trig / hyperbolic functions (desugared to base(x) ** -1).
        "sec",
        "csc",
        "cot",
        "sech",
        "csch",
        "coth",
        # Desugared to ``u ** Fraction(1, 3)``; see ``_apply_func``.
        "cbrt",
        # SymPy spellings with a Python constructor but no node of their own,
        # desugared to their definitions (mirrors ``desugar_call`` in
        # ``alkahest-core/src/parse.rs``): factorial/binomial through gamma,
        # harmonic through digamma (or zeta/hurwitz_zeta for an order m >= 2),
        # the inverse reciprocal functions through atan/acos/asin/atanh/acosh/
        # asinh of 1/u, and the aliases Abs and ln.  (``erfi`` is a primitive
        # of its own, listed with erf above.)
        "factorial",
        "binomial",
        "harmonic",
        "acot",
        "asec",
        "acsc",
        "acoth",
        "asech",
        "acsch",
        "Abs",
        "ln",
        # Complex parts and extrema (nodes of their own).
        "re",
        "im",
        "arg",
        "conjugate",
        "min",
        "max",
    }
)

# Reciprocal trig / hyperbolic functions map to the elementary primitive they
# are the reciprocal of; a call ``f(x)`` is desugared to ``base(x) ** -1`` so no
# dedicated ``sec``/``csc``/… node is ever built and everything downstream
# (diff, eval, integrate, simplify) runs on the existing cos/sin/tan/cosh/sinh/
# tanh primitives.  Mirrors the desugar in ``alkahest-core/src/parse.rs``.
_RECIPROCAL_BASE: dict[str, str] = {
    "sec": "cos",
    "csc": "sin",
    "cot": "tan",
    "sech": "cosh",
    "csch": "sinh",
    "coth": "tanh",
}

# Inverse reciprocal functions: ``acot(u) = atan(1/u)`` and so on, the
# principal-branch identities on the reals (SymPy's conventions).  Desugared
# like the reciprocal functions above; mirrors ``desugar_call`` in
# ``alkahest-core/src/parse.rs``.
_INVERSE_RECIPROCAL_BASE: dict[str, str] = {
    "acot": "atan",
    "asec": "acos",
    "acsc": "asin",
    "acoth": "atanh",
    "asech": "acosh",
    "acsch": "asinh",
}

# ---------------------------------------------------------------------------
# Lexer
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(
    r"""
      (?P<num>   \d+(?:\.\d*)?(?:[eE][+\-]?\d+)?   # int or float: 3  3.14  1e5  1.5e-3
               | \.\d+(?:[eE][+\-]?\d+)?            # .5  .5e3
      )
    | (?P<ident> [A-Za-z_][A-Za-z0-9_]*|∞)     # identifier, or the printed +oo
    | (?P<pow2>  \*\*)                               # ** (must come before *)
    | (?P<op>    [+\-*/^(),])                        # single-char ops and delimiters
    | (?P<ws>    [ \t\r\n]+)                         # whitespace (skip)
    """,
    re.VERBOSE,
)

_Token = tuple[str, str, int]  # (kind, text, offset)


def _tokenize(source: str) -> list[_Token]:
    tokens: list[_Token] = []
    pos = 0
    n = len(source)
    while pos < n:
        m = _TOKEN_RE.match(source, pos)
        if m is None:
            raise ParseError(
                f"unexpected character {source[pos]!r} at offset {pos}",
                span=(pos, pos + 1),
                remediation="only ASCII arithmetic expressions are supported",
            )
        kind = m.lastgroup
        text = m.group()
        offset = m.start()
        if kind == "ws":
            pass
        elif kind == "num":
            tokens.append((_TK_NUM, text, offset))
        elif kind == "ident":
            tokens.append((_TK_IDENT, text, offset))
        elif kind == "pow2":
            tokens.append(("**", text, offset))
        else:  # op
            tokens.append((text, text, offset))
        pos = m.end()
    tokens.append((_TK_EOF, "", n))
    return tokens


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


class _Parser:
    __slots__ = ("_pool", "_pos", "_source", "_symbols", "_tokens")

    def __init__(self, source: str, pool, symbols: dict[str, object]) -> None:
        self._source = source
        self._pool = pool
        self._symbols = symbols
        self._tokens = _tokenize(source)
        self._pos = 0

    # -- token helpers --

    def _peek(self) -> _Token:
        return self._tokens[self._pos]

    def _advance(self) -> _Token:
        tok = self._tokens[self._pos]
        if tok[0] != _TK_EOF:
            self._pos += 1
        return tok

    def _expect(self, kind: str) -> _Token:
        tok = self._advance()
        if tok[0] != kind:
            if tok[0] == _TK_EOF:
                raise ParseError(
                    f"expected {kind!r} but reached end of input",
                    span=(tok[2], tok[2]),
                )
            raise ParseError(
                f"expected {kind!r}, got {tok[1]!r}",
                span=(tok[2], tok[2] + len(tok[1])),
            )
        return tok

    # -- entry point --

    def parse(self):
        if self._peek()[0] == _TK_EOF:
            raise ParseError("empty expression", span=(0, 0))
        expr = self._run(0)
        tok = self._peek()
        if tok[0] != _TK_EOF:
            raise ParseError(
                f"unexpected token {tok[1]!r}",
                span=(tok[2], tok[2] + len(tok[1])),
            )
        return expr

    # -- trampoline --
    #
    # The grammar is recursive, but the parser is not: every production is a
    # generator, and where a recursive-descent parser would call
    # ``self._expr(rbp)`` for a sub-expression, a production here does
    # ``yield rbp`` and receives the parsed sub-expression back.  ``_run``
    # keeps the pending productions on an explicit list, so nesting depth
    # costs list entries rather than interpreter frames: ``((((…x…))))`` a
    # hundred thousand levels deep used to escape as ``RecursionError`` (not a
    # ``ParseError``, and — for an ``except Exception`` caller — the same
    # stack exhaustion that recursion guards exist to prevent).  The depth is
    # still bounded, by ``_MAX_PARSE_DEPTH``, with a ``ParseError``.

    def _run(self, rbp: int):
        stack = [self._expr(rbp)]
        value = None
        while True:
            try:
                request = stack[-1].send(value)
            except StopIteration as done:
                stack.pop()
                if not stack:
                    return done.value
                value = done.value
                continue
            if len(stack) >= _MAX_PARSE_DEPTH:
                offset = self._peek()[2]
                raise ParseError(
                    f"expression nesting too deep: exceeds the limit of {_MAX_PARSE_DEPTH} "
                    "levels (parentheses, prefix signs, powers, function arguments)",
                    span=(offset, offset + 1),
                    remediation=(
                        "reshape the input with less nesting; expressions deeper than "
                        "this are refused by every operation (E-DEPTH-001) anyway"
                    ),
                    code="E-PARSE-004",
                )
            stack.append(self._expr(request))
            value = None

    # -- Pratt expression --

    def _expr(self, rbp: int):
        tok = self._advance()
        left = yield from self._nud(tok)
        while True:
            tok = self._peek()
            kind = tok[0]
            lbp = _INFIX_BP.get(kind, 0)
            if lbp <= rbp:
                break
            self._advance()
            if kind == "+" or kind == "-":
                left = yield from self._additive_run(left, kind)
            elif kind == "*" or kind == "/":
                left = yield from self._multiplicative_run(left, kind, tok[2])
            else:
                left = yield from self._led(tok, left)
        return left

    # -- n-ary runs --
    #
    # A run of one precedence level, ``a + b - c + d`` or ``a * b * c``, is
    # gathered and interned with a single ``pool.add`` / ``pool.mul`` call.
    # Folding it left to right (``left + right`` per operator) interned a new,
    # one-wider flat ``Add`` at every step: quadratic time, and quadratic pool
    # memory the pool never gives back.  The node is the same either way:
    # ``add`` flattens nested children and sorts canonically, so the one-shot
    # constructor sees exactly the operand multiset the fold would have
    # spliced together.  ``mul`` sorts only when every factor commutes, so a
    # product goes through ``_mul_left_fold``, which reproduces the fold's
    # sorted-prefix shape.  ``tests/test_py_wrapper_boundary.py`` checks both
    # against the fold on random inputs, non-commutative symbols included.

    def _additive_run(self, left, kind: str):
        ops = []
        while True:
            ops.append((kind, (yield _BP_ADD)))
            kind = self._peek()[0]
            if kind != "+" and kind != "-":
                break
            self._advance()
        if type(left) is _Expr and all(type(r) is _Expr for _, r in ops):
            # `left - r` is `left + (-1)*r`, which is exactly what `-r` builds.
            terms = [left]
            terms.extend(r if k == "+" else -r for k, r in ops)
            try:
                # Structural, on purpose: the operators also fold `a - a` to
                # `0` and add two exact literals, but the parser reads what
                # the text says, so `parse(str(e)) == e` holds for an
                # expression built without those folds (`(0 + 0 + x)`).
                return self._pool.add(terms)
            except _PoolError:
                # Operands from a caller-supplied symbol map that live in a
                # different pool: the fold below reproduces the operators'
                # own behaviour (build there, or raise the mismatch).
                pass
        for k, r in ops:
            left = left + r if k == "+" else left - r
        return left

    def _multiplicative_run(self, left, kind: str, offset: int):
        factors = [left]
        while True:
            right = yield _BP_MUL
            if kind == "*":
                factors.append(right)
            else:
                # Division goes through `Expr.__truediv__`, which owns the
                # literal-zero check; the quotient then heads the next run.
                try:
                    num = self._product(factors)
                    # ``3/4`` between two integer literals is the exact
                    # rational ``3/4`` (what ``str`` prints a rational as).
                    # Mirrors the Rust parser's ``Tok::Slash`` arm.
                    folded = None
                    if type(num) is _Expr and type(right) is _Expr:
                        n_node, d_node = num._node_exact(), right._node_exact()
                        if (
                            n_node[0] == "integer"
                            and d_node[0] == "integer"
                            and d_node[1] != 0
                            and n_node[1] % d_node[1] != 0
                        ):
                            folded = self._pool.rational(n_node[1], d_node[1])
                    factors = [folded if folded is not None else num / right]
                except ZeroDivisionError:
                    raise _DivisionByZeroParseError(
                        "division by zero",
                        span=(offset, offset + 1),
                        remediation="the divisor is the literal 0",
                        code="E-PARSE-002",
                    ) from None
            tok = self._peek()
            kind, offset = tok[0], tok[2]
            if kind != "*" and kind != "/":
                break
            self._advance()
        return self._product(factors)

    def _product(self, factors: list):
        if len(factors) == 1:
            return factors[0]
        if all(type(f) is _Expr for f in factors):
            try:
                # Not `mul`: with a non-commutative factor the fold sorts
                # only the commutative prefix, and `_mul_left_fold` builds
                # exactly that node (see its docstring).
                return self._pool._mul_left_fold(factors)
            except _PoolError:
                pass  # foreign-pool operands: see `_additive_run`
        acc = factors[0]
        for f in factors[1:]:
            acc = acc * f
        return acc

    # -- null denotation (prefix / atom) --

    def _nud(self, tok):
        kind, text, offset = tok
        pool = self._pool

        if kind == _TK_NUM:
            if "." in text or "e" in text.lower():
                # Not ``pool.float(float(text), 53)``: a literal longer than
                # an ``f64`` holds (a printed high-precision float) is read at
                # a precision that keeps its digits.  Shared with the Rust
                # parser (``alkahest_core::parse::float_literal``).  The lexer
                # has already checked the shape, so ``None`` here means the
                # value is out of range — ``1e999999999``, past even the
                # arbitrary-precision exponent — which is refused rather than
                # read as ``inf`` or ``0``.
                node = pool._float_literal(text)
                if node is None:
                    raise ParseError(
                        f"number literal out of range: {text}",
                        span=(offset, offset + len(text)),
                    )
                return node
            # Not ``pool.integer(int(text))``: ``int`` refuses a literal
            # longer than ``sys.get_int_max_str_digits()`` (4300 by default)
            # with a ``ValueError``, and is quadratic below that.  The kernel
            # reads the digits directly, at any length.
            return pool._integer_literal(text)

        if kind == _TK_IDENT:
            # Function call?
            if self._peek()[0] == "(":
                return (yield from self._funcall(text, offset))
            # Symbol: look up in the caller-supplied map first, then intern.
            sym = self._symbols.get(text)
            if sym is None:
                if text == "oo" or text == "∞":
                    # SymPy's spelling of +∞.  As a plain symbol it slipped past
                    # every ``hi == pool.pos_infinity()`` check and came back
                    # substituted into closed forms (``r^(1 + oo)``).
                    return pool.pos_infinity()
                elif text == "I":
                    # The imaginary unit (``Domain.Complex``), which is what
                    # ``str`` prints as ``I``.  A real symbol here silently
                    # changed the meaning of re-parsed text.  A caller who
                    # wants a variable named ``I`` binds it in ``symbols``.
                    sym = pool.imaginary_unit()
                elif text == "E":
                    # Euler's number (SymPy's spelling of ``exp(1)``).
                    sym = _apply_func("exp", [pool.integer(1)], offset, pool)
                elif text in _CONSTANT_CONSTRUCTORS:
                    # ``pool.symbol("pi")`` is an ordinary variable that only
                    # prints as ``pi``; the constant has its own constructor.
                    sym = getattr(pool, _CONSTANT_CONSTRUCTORS[text])()
                else:
                    sym = pool.symbol(text)
                self._symbols[text] = sym
            return sym

        if kind == "-":
            operand = yield _BP_UNARY
            folded = _negate_literal(pool, operand)
            return -operand if folded is None else folded

        if kind == "+":
            return (yield _BP_UNARY)

        if kind == "(":
            if self._peek()[0] == ")":
                raise ParseError(
                    "empty parentheses",
                    span=(offset, offset + 1),
                    remediation="parentheses must contain an expression",
                )
            inner = yield 0
            self._expect(")")
            return inner

        raise ParseError(
            f"unexpected token {text!r}",
            span=(offset, offset + len(text)),
        )

    # -- left denotation (infix) --

    def _led(self, tok, left):
        # `+ - * /` never reach here: `_expr` hands them to the n-ary runs.
        kind, text, offset = tok

        if kind in ("^", "**"):
            # Right-associative: use BP_POW - 1 as the right-binding-power.
            right = yield _BP_POW - 1
            # `pow_expr` takes the exponent node as-is.  Going through `**`
            # instead would round-trip it via `PyExpr.__pow__`, which falls back
            # to an f64 exponent when the integer does not fit in an i64 — a
            # silent precision loss.  For an exponent that *does* fit the two
            # build the identical node, so there is nothing to gain from the
            # detour.  (Only reachable for negative exponents since the parser
            # started folding `-<literal>`; it was always live for huge positive
            # ones.)
            return left.pow_expr(right)

        raise ParseError(
            f"unexpected token {text!r} in infix position",
            span=(offset, offset + len(text)),
        )
        yield  # unreachable; makes this a generator like every production

    # -- function call --

    def _funcall(self, name: str, offset: int):
        self._advance()  # consume "("
        # ``RootOf`` binds its polynomial's variable: its arguments are read
        # against an empty table, so the printer's placeholder ``x`` is neither
        # resolved to the caller's ``x`` nor added to the caller's table.
        outer = self._symbols
        if name == "RootOf":
            self._symbols = {}
        try:
            args = []
            if self._peek()[0] != ")":
                args.append((yield 0))
                while self._peek()[0] == ",":
                    self._advance()  # consume ","
                    args.append((yield 0))
            self._expect(")")
            bound = self._symbols
        finally:
            self._symbols = outer
        if name == "RootOf":
            return _apply_root_of(args, bound, offset)
        special = _apply_undefined(name, args, offset, self._pool, self._symbols)
        if special is not None:
            return special
        if name in _PDE_HEADS:
            return _apply_pde_head(name, args, offset)
        return _apply_func(name, args, offset, self._pool)


def _apply_root_of(args: list, bound: dict, offset: int):
    """``RootOf(p, k)`` / ``RootOf(p, v, k)`` → :func:`alkahest.root_of`.

    *bound* is the table the arguments were read against, so its symbols are
    exactly the polynomial's free names.  Mirrors ``Parser::parse_root_of`` in
    ``alkahest-core/src/parse.rs``: a printed ``RootOf(x^3 - x - 1, 0)`` reads
    back as the identical node.
    """
    import alkahest as _ak

    span = (offset, offset + len("RootOf"))
    usage = (
        "RootOf(poly, index) or RootOf(poly, var, index) takes a polynomial with "
        "rational coefficients, optionally its variable, and a non-negative integer index"
    )
    if len(args) not in (2, 3):
        raise ParseError(usage, span=span)
    node = args[-1]._node_exact()
    if node[0] != "integer" or node[1] < 0:
        raise ParseError(usage, span=span)
    index = node[1]
    free = [s for s in bound.values() if isinstance(s, _Expr) and s.node()[0] == "symbol"]
    if len(args) == 3:
        var = args[1]
        if var.node()[0] != "symbol":
            raise ParseError(usage, span=span)
        if any(s != var for s in free):
            raise ParseError(
                "RootOf: the polynomial has a free symbol other than its variable; "
                "a RootOf with symbolic coefficients is not supported",
                span=span,
            )
    elif len(free) == 1:
        var = free[0]
    elif not free:
        raise ParseError("RootOf: the polynomial has no variable", span=span)
    else:
        raise ParseError(
            "RootOf(poly, index): the polynomial has several free symbols; name its "
            "variable with RootOf(poly, var, index) (symbolic coefficients are not supported)",
            span=span,
        )
    try:
        return _ak.root_of(args[0], var, index)
    except _ak.SolverError as exc:
        raise ParseError(f"RootOf: {exc}", span=span) from exc


_PDE_HEADS = {
    "Sum": 4,
    "Indexed": (2, 3),
    "KroneckerDelta": 2,
    "RootOfFamily": 4,
    "Integral": (2, 4),
    "Product": 4,
}


def _apply_pde_head(name: str, args: list, offset: int):
    """``Sum``, ``Indexed``, ``KroneckerDelta``, ``RootOfFamily`` and ``Integral`` — the PDE
    layer's reserved heads, built through their validating constructors.
    Mirrors ``Parser::parse_pde_head`` in ``alkahest-core/src/parse.rs``."""
    from alkahest.experimental import _pde

    span = (offset, offset + len(name))
    want = _PDE_HEADS[name]
    allowed = want if isinstance(want, tuple) else (want,)
    if len(args) not in allowed:
        wanted = " or ".join(str(w) for w in allowed)
        raise ParseError(f"{name} takes {wanted} arguments, got {len(args)}", span=span)
    try:
        if name == "Integral":
            return _pde.Integral(*args)
        if name == "Sum":
            return _pde.Sum(*args)
        if name == "Indexed" and len(args) == 3:
            from alkahest.experimental import _many_body

            return _many_body.particle(*args)
        if name == "Indexed":
            return _pde.Indexed(*args)
        if name == "Product":
            from alkahest.experimental import _many_body

            return _many_body.Prod(*args)
        if name == "KroneckerDelta":
            return _pde.KroneckerDelta(*args)
        node = args[3]._node_exact()
        if node[0] != "integer":
            raise ParseError("RootOfFamily: the branch must be an integer", span=span)
        return _pde.RootOfFamily(args[0], args[1], args[2], node[1])
    except (_pde.PdeError, _native_pair_sum_error()) as exc:
        raise ParseError(f"{name}: {exc}", span=span) from exc


def _native_pair_sum_error():
    from alkahest import alkahest as _native

    return getattr(_native, "PairSumError", ParseError)


def _declared_function(name: str, symbols) -> bool:
    """Whether *symbols* declares *name* an undefined function.

    The declaration is an application of that function bound to its own name,
    ``{"f": pool.func("f", [t])}`` — the same convention as the Rust parser.
    An undeclared unknown name stays a parse error, so a typo does not
    silently become a new function.
    """
    import alkahest as _ak

    bound = symbols.get(name) if symbols else None
    # ``alkahest.experimental.Function("f")`` declares ``f`` as well.
    if getattr(bound, "_alkahest_undefined_function", False):
        return getattr(bound, "name", None) == name and _ak._is_undefined_function_name(name)
    if not isinstance(bound, _Expr):
        return False
    node = bound.node()
    return node[0] == "func" and node[1] == name and _ak._is_undefined_function_name(name)


def _apply_undefined(name: str, args: list, offset: int, pool, symbols):
    """``Derivative(e, v, …)``, ``Subs(e, x, v)`` and a declared ``f(…)``.

    These make the printed derivative of an undefined function
    (``Derivative(f(t), t)``, ``Subs(Derivative(f(_xi_1), _xi_1), _xi_1, t^2)``)
    read back.  Returns ``None`` for any other name.  Mirrors
    ``Parser::parse_undefined_call`` in ``alkahest-core/src/parse.rs``.
    """
    import alkahest as _ak

    span = (offset, offset + len(name))
    if name not in ("Derivative", "Subs"):
        if not _declared_function(name, symbols):
            return None
        if not args:
            raise ParseError(f"{name}() needs at least one argument", span=span)
        return pool.func(name, args)

    def is_symbol(e):
        return isinstance(e, _Expr) and e.node()[0] == "symbol"

    if name == "Derivative":
        if len(args) < 2 or not all(is_symbol(v) for v in args[1:]):
            raise ParseError(
                "Derivative(expr, var, …) takes an expression and one or more variables",
                span=span,
            )
        cur = args[0]
        for v in args[1:]:
            try:
                cur = _ak.diff(cur, v).value
            except _ak.DiffError as exc:
                raise ParseError(f"Derivative: {exc}", span=span) from exc
        return cur
    if len(args) != 3 or not is_symbol(args[1]):
        raise ParseError(
            "Subs(expr, var, value) takes an expression, a variable and a value",
            span=span,
        )
    return _ak.subs(args[0], {args[1]: args[2]})


def _apply_func(name: str, args: list, offset: int, pool=None):
    # Local import to avoid circular dependency at module load time.
    import alkahest as _ak

    _funcs = {
        "sin": _ak.sin,
        "cos": _ak.cos,
        "tan": _ak.tan,
        "sinh": _ak.sinh,
        "cosh": _ak.cosh,
        "tanh": _ak.tanh,
        "asin": _ak.asin,
        "acos": _ak.acos,
        "atan": _ak.atan,
        "asinh": _ak.asinh,
        "acosh": _ak.acosh,
        "atanh": _ak.atanh,
        "atan2": _ak.atan2,
        "exp": _ak.exp,
        "log": _ak.log,
        "sqrt": _ak.sqrt,
        "abs": _ak.abs,
        "sign": _ak.sign,
        "floor": _ak.floor,
        "ceil": _ak.ceil,
        "round": _ak.round,
        "erf": _ak.erf,
        "erfc": _ak.erfc,
        "erfi": _ak.erfi,
        "gamma": _ak.gamma,
        "lambert_w": _ak.lambert_w,
        "lambert_wm1": _ak.lambert_wm1,
        "digamma": _ak.digamma,
        "bessel_j0": _ak.bessel_j0,
        "bessel_j1": _ak.bessel_j1,
        # Elliptic special functions (parameter convention m = k^2).
        "EllipticK": _ak.elliptic_k,
        "EllipticE": _ak.elliptic_e,  # 1 arg (complete) or 2 args (incomplete)
        "EllipticF": _ak.elliptic_f,
        "EllipticPi": _ak.elliptic_pi,
        "JacobiSN": _ak.jacobi_sn,
        "JacobiCN": _ak.jacobi_cn,
        "JacobiDN": _ak.jacobi_dn,
        "JacobiAmplitude": _ak.jacobi_am,
        "WeierstrassP": _ak.weierstrass_wp,
        "WeierstrassPPrime": _ak.weierstrass_wp_prime,
        # The non-elementary output basis (3.10.0).  The integrator emits
        # these, so the parser has to be able to read them back; mirrors
        # ``KNOWN_FUNCS`` in ``alkahest-core/src/parse.rs``.  The spelling is
        # the *node* name, not the Python constructor's name — ``Si(x)`` is
        # what ``str(expr)`` prints, and a round trip is the whole point.
        "Ei": _ak.exp_integral_ei,
        "li": _ak.log_integral,
        "Si": _ak.sin_integral,
        "Ci": _ak.cos_integral,
        "Shi": _ak.sinh_integral,
        "Chi": _ak.cosh_integral,
        "fresnels": _ak.fresnels,
        "fresnelc": _ak.fresnelc,
        "dilog": _ak.dilog,
        "trigamma": _ak.trigamma,
        # Orthogonal polynomials (G11a): the node, never the expansion, so
        # that ``parse(str(e))`` reproduces ``e``.
        "legendre_p": _functools.partial(_ak.legendre_p, expand=False),
        "assoc_legendre_p": _functools.partial(_ak.assoc_legendre_p, expand=False),
        "hermite_h": _functools.partial(_ak.hermite_h, expand=False),
        "hermite_he": _functools.partial(_ak.hermite_he, expand=False),
        "laguerre_l": _functools.partial(_ak.laguerre_l, expand=False),
        "assoc_laguerre_l": _functools.partial(_ak.assoc_laguerre_l, expand=False),
        "chebyshev_t": _functools.partial(_ak.chebyshev_t, expand=False),
        "chebyshev_u": _functools.partial(_ak.chebyshev_u, expand=False),
        "gegenbauer_c": _functools.partial(_ak.gegenbauer_c, expand=False),
        "jacobi_p": _functools.partial(_ak.jacobi_p, expand=False),
        # Bessel, Airy, zeta, polylog (G11b): the node, not the half-integer
        # expansion, so that ``parse(str(e))`` reproduces ``e``.
        "bessel_j": _functools.partial(_ak.bessel_j, expand=False),
        "bessel_y": _functools.partial(_ak.bessel_y, expand=False),
        "bessel_i": _functools.partial(_ak.bessel_i, expand=False),
        "bessel_k": _functools.partial(_ak.bessel_k, expand=False),
        "spherical_jn": _functools.partial(_ak.spherical_jn, expand=False),
        "spherical_yn": _functools.partial(_ak.spherical_yn, expand=False),
        "airy_ai": _ak.airy_ai,
        "airy_bi": _ak.airy_bi,
        "airy_ai_prime": _ak.airy_ai_prime,
        "airy_bi_prime": _ak.airy_bi_prime,
        "zeta": _ak.zeta,
        "hurwitz_zeta": _ak.hurwitz_zeta,
        "polylog": _ak.polylog,
        "polygamma": _ak.polygamma,
        "zeta_prime": _ak.zeta_prime,
        "zeta_deriv": _ak.zeta_deriv,
        "loggamma": _ak.loggamma,
        "hankel1": _functools.partial(_ak.hankel1, expand=False),
        "hankel2": _functools.partial(_ak.hankel2, expand=False),
        "beta": _ak.beta,
        "uppergamma": _ak.uppergamma,
        "lowergamma": _ak.lowergamma,
        # Not nodes: built from their definitions by the Python constructors
        # (``factorial(n) = gamma(n + 1)``, exact for an integer literal).
        "factorial": _ak.factorial,
        "binomial": _ak.binomial,
        "harmonic": _ak.harmonic,
        "Abs": _ak.abs,
        "ln": _ak.log,
        "re": _ak.re,
        "im": _ak.im,
        "arg": _ak.arg,
        "conjugate": _ak.conjugate,
        "min": _ak.min,
        "max": _ak.max,
    }
    # ``hyper(p, q, a1..ap, b1..bq, z)`` — the printed form of
    # ``alkahest.hyper([a…], [b…], z)``; the two leading integers split the
    # parameter list.  Mirrors ``crate::specfun::hyper::parts``.
    if name == "hyper":
        span = (offset, offset + len(name))
        try:
            p, q = int(str(args[0])), int(str(args[1]))
        except (IndexError, ValueError):
            raise ParseError(
                "hyper(p, q, a1..ap, b1..bq, z) needs integer literals p and q",
                span=span,
            ) from None
        if p < 0 or q < 0 or len(args) != p + q + 3:
            raise ParseError(
                f"hyper({p}, {q}, ...) takes {p + q + 3} arguments, got {len(args)}",
                span=span,
            )
        return _ak.hyper(list(args[2 : 2 + p]), list(args[2 + p : 2 + p + q]), args[-1])
    # Desugar ``cbrt(u)`` to ``u ** (1/3)``.  It is not a registered primitive
    # and is not being made one: the power node already differentiates,
    # evaluates, simplifies and integrates.  The one thing this does not
    # reproduce is ``math.cbrt``'s real branch on negatives — ``cbrt(-8)`` is
    # ``(-8) ** (1/3)``, which the numeric interpreter reports as no-value
    # rather than as ``-2``.  That is a refusal, not a wrong answer, and it is
    # the principal-branch convention the pool already uses for fractional
    # powers.  Mirrors the desugar in ``alkahest-core/src/parse.rs``.
    if name == "cbrt":
        if len(args) != 1:
            raise ParseError(
                f"cbrt takes exactly 1 argument, got {len(args)}",
                span=(offset, offset + len(name)),
            )
        if pool is None:
            raise ParseError(
                "cbrt requires a pool to build its exponent",
                span=(offset, offset + len(name)),
            )
        return args[0].pow_expr(pool.rational(1, 3))
    # Desugar reciprocal trig/hyperbolic calls to ``base(x) ** -1``.  Only the
    # single-argument form is meaningful; any other arity is a parse error.
    base = _RECIPROCAL_BASE.get(name)
    if base is not None:
        if len(args) != 1:
            raise ParseError(
                f"{name} takes exactly 1 argument, got {len(args)}",
                span=(offset, offset + len(name)),
            )
        return _funcs[base](*args) ** -1
    base = _INVERSE_RECIPROCAL_BASE.get(name)
    if base is not None:
        if len(args) != 1:
            raise ParseError(
                f"{name} takes exactly 1 argument, got {len(args)}",
                span=(offset, offset + len(name)),
            )
        inverse = {
            "atan": _ak.atan,
            "acos": _ak.acos,
            "asin": _ak.asin,
            "atanh": _ak.atanh,
            "acosh": _ak.acosh,
            "asinh": _ak.asinh,
        }[base]
        return inverse(args[0] ** -1)

    fn = _funcs.get(name)
    if fn is None:
        raise ParseError(
            f"unknown function {name!r}",
            span=(offset, offset + len(name)),
            remediation=(
                "known functions: "
                + ", ".join(
                    sorted(set(_funcs) | set(_RECIPROCAL_BASE) | set(_INVERSE_RECIPROCAL_BASE))
                )
            ),
        )
    # A wrong argument count (``sin()``, ``sin(x, x)``, ``EllipticPi(x)``) is
    # a parse error, as it is in the Rust parser — not a ``TypeError`` from
    # the constructor, which is not an ``AlkahestError`` at all.
    lo, hi = _ARITY.get(name, (1, 1))
    if not lo <= len(args) <= hi:
        want = f"at least {lo}" if hi >= 1 << 30 else str(lo) if lo == hi else f"{lo} or {hi}"
        noun = "argument" if lo == hi == 1 else "arguments"
        raise ParseError(
            f"{name} takes {want} {noun}, got {len(args)}",
            span=(offset, offset + len(name)),
        )
    return fn(*args)


# Argument counts of the parser's functions that are not unary.  Mirrors
# ``known_func_arity`` in ``alkahest-core/src/kernel/func_arity.rs``.
_ARITY: dict[str, tuple[int, int]] = {
    "atan2": (2, 2),
    "EllipticE": (1, 2),
    "EllipticF": (2, 2),
    "EllipticPi": (3, 3),
    "legendre_p": (2, 2),
    "hermite_h": (2, 2),
    "hermite_he": (2, 2),
    "laguerre_l": (2, 2),
    "chebyshev_t": (2, 2),
    "chebyshev_u": (2, 2),
    "assoc_legendre_p": (3, 3),
    "assoc_laguerre_l": (3, 3),
    "gegenbauer_c": (3, 3),
    "jacobi_p": (4, 4),
    "bessel_j": (2, 2),
    "bessel_y": (2, 2),
    "bessel_i": (2, 2),
    "bessel_k": (2, 2),
    "spherical_jn": (2, 2),
    "spherical_yn": (2, 2),
    "hurwitz_zeta": (2, 2),
    "polylog": (2, 2),
    "polygamma": (2, 2),
    "hankel1": (2, 2),
    "hankel2": (2, 2),
    "beta": (2, 2),
    "uppergamma": (2, 2),
    "lowergamma": (2, 2),
    "binomial": (2, 2),
    "harmonic": (1, 2),
    "min": (2, 1 << 30),
    "max": (2, 1 << 30),
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


# Identifiers read as kernel constants, and the ``ExprPool`` method that builds
# each one.
_CONSTANT_CONSTRUCTORS = {
    "pi": "pi",
    "EulerGamma": "euler_gamma",
    "Catalan": "catalan",
    "Glaisher": "glaisher",
    "GoldenRatio": "golden_ratio",
}


def parse(source: str, pool=None, symbols: dict[str, object] | None = None):
    """Parse a mathematical expression string into an :class:`~alkahest.Expr`.

    Uses a Pratt (top-down operator precedence) recursive-descent parser.

    Parameters
    ----------
    source : str
        Expression string, e.g. ``"sin(x)^2 + cos(x)^2"``.
    pool : ExprPool, optional
        Expression pool used to intern new symbols and constants.  Defaults to
        the pool of the active ``alkahest.context(pool=...)`` block, else
        :func:`alkahest.default_pool`.
    symbols : dict[str, Expr] | None
        Optional pre-bound symbol map.  Identifiers not in the map are
        created via ``pool.symbol(name)`` and added to the map so they are
        reused within the same call.

        Reserved names, read as constants when *not* in the map (so that
        ``parse(str(e)) == e``): ``I`` is :meth:`ExprPool.imaginary_unit`,
        ``E`` is ``exp(1)``, ``oo`` and ``\u221e`` are
        :meth:`ExprPool.pos_infinity`; ``pi``, ``EulerGamma``, ``Catalan``,
        ``Glaisher`` and ``GoldenRatio`` are the constants
        :meth:`ExprPool.pi`, :meth:`ExprPool.euler_gamma`, … that every
        evaluator knows the value of.  To use one of these names as a
        *variable*, bind it: ``parse("E*x", pool, {"E": pool.symbol("E")})``
        (``pool.symbol("pi")`` is such a variable — it prints as ``pi`` but is
        not ``π``).
        ``3/4`` between integer literals is the exact rational ``3/4``.

    Returns
    -------
    Expr
        The parsed expression.

    Raises
    ------
    ParseError
        On a lexical or syntax error, with ``.span`` set to the byte range
        of the offending token.

    Examples
    --------
    >>> import alkahest
    >>> pool = alkahest.ExprPool()
    >>> x = pool.symbol("x")
    >>> e = alkahest.parse("x^2 + 2*x + 1", pool, {"x": x})
    >>> alkahest.parse("sin(x)^2 + cos(x)^2", pool, {"x": x})
    sin(x)^2 + cos(x)^2
    """
    if pool is None:
        from ._context import active_pool
        from .alkahest import default_pool

        pool = active_pool()
        if pool is None:
            pool = default_pool()
    if symbols is None:
        symbols = {}
    return _Parser(source, pool, symbols).parse()
