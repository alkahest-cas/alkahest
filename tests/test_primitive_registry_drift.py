"""Every registered primitive reaches every per-name table on the Python side.

The native registry (``alkahest.alkahest._primitive_table()``) is the one list
of primitives; the Python parser, the constructors, the units checker and the
renderers either read it or are checked against it here, so a primitive added
to the registry and forgotten somewhere fails this file rather than surfacing
later as an ``unknown function`` or an ``E-UNIT-005``.
"""

from __future__ import annotations

import alkahest
import pytest
from alkahest import alkahest as _native
from alkahest import experimental
from alkahest._parse import _CONSTRUCTOR_OF_NODE, _function_table

TABLE = _native._primitive_table()
NAMES = [row["name"] for row in TABLE]

# Constructors surfaced under ``alkahest.experimental`` instead of the frozen
# top-level ``__all__``.
_EXPERIMENTAL_CONSTRUCTORS = {"heaviside", "dirac_delta"}

# Top-level constructors kept out of ``__all__`` so ``from alkahest import *``
# does not replace the builtins of the same name (``alkahest.min(a, b)`` is the
# spelling).
_NOT_STAR_EXPORTED = {"min", "max"}


def _call_text(row) -> str:
    if row["name"] == "hyper":
        return "hyper(0, 1, x, x)"
    return f"{row['name']}({', '.join(['x'] * row['min_args'])})"


def test_table_is_the_registry():
    assert len(NAMES) == len(set(NAMES)) > 80
    assert sorted(NAMES) == NAMES
    for name in ("sin", "erf", "gamma", "bessel_j", "lambert_wm1", "heaviside", "diracdelta"):
        assert name in NAMES
    log = next(r for r in TABLE if r["name"] == "log")
    assert log["aliases"] == ["ln"]


@pytest.mark.parametrize("row", TABLE, ids=NAMES)
def test_python_parser_reads_every_primitive(row):
    pool = alkahest.ExprPool()
    x = pool.symbol("x")
    e = alkahest.parse(_call_text(row), pool, {"x": x})
    node = e.node()
    assert node[0] == "func", node
    assert node[1] == row["name"], node
    # The printed form reads back as the same node.
    assert alkahest.parse(str(e), pool, {"x": x}) == e


@pytest.mark.parametrize("row", TABLE, ids=NAMES)
def test_every_primitive_has_an_exported_constructor(row):
    attr = _CONSTRUCTOR_OF_NODE.get(row["name"], row["name"])
    if attr in _EXPERIMENTAL_CONSTRUCTORS:
        assert callable(getattr(experimental, attr)), attr
    elif attr in _NOT_STAR_EXPORTED:
        assert attr not in alkahest.__all__, attr
        assert callable(getattr(alkahest, attr)), attr
    else:
        assert attr in alkahest.__all__, attr
        assert callable(getattr(alkahest, attr)), attr
    # The parser's table holds every primitive and every alias, with the
    # registry's argument counts.
    table = _function_table()
    for spelling in (row["name"], *row["aliases"]):
        _, lo, hi = table[spelling]
        assert lo == row["min_args"], spelling
        assert (hi >= 1 << 30) if row["max_args"] is None else hi == row["max_args"]


def test_parser_arity_errors_use_the_registry():
    pool = alkahest.ExprPool()
    x = pool.symbol("x")
    with pytest.raises(alkahest.ParseError, match="takes 1 argument"):
        alkahest.parse("heaviside(x, x)", pool, {"x": x})
    with pytest.raises(alkahest.ParseError, match="takes 3 arguments"):
        alkahest.parse("EllipticPi(x)", pool, {"x": x})


def test_unknown_function_remediation_names_every_primitive():
    with pytest.raises(alkahest.ParseError) as info:
        alkahest.parse("frobnicate(x)")
    text = info.value.remediation
    for row in TABLE:
        assert row["name"] in text, row["name"]


def test_every_primitive_has_a_units_rule():
    unsupported = {r["name"] for r in TABLE if r["units"] == "unsupported"}
    # δ(t) carries the reciprocal unit of t; the checker refuses it on purpose.
    assert unsupported == {"diracdelta"}


@pytest.mark.parametrize("row", TABLE, ids=NAMES)
def test_every_primitive_renders(row):
    pool = alkahest.ExprPool()
    x = pool.symbol("x")
    e = alkahest.parse(_call_text(row), pool, {"x": x})
    tex = alkahest.latex(e)
    assert tex
    assert alkahest.unicode_str(e)
    if row["latex"] is not None:
        assert tex.startswith(row["latex"]), (tex, row["latex"])


def test_missing_constructor_is_a_parse_error(monkeypatch):
    """A registered primitive with no Python constructor is reported as an
    ``AlkahestError`` naming it, not an ``AttributeError`` from the parser."""
    from alkahest import _parse

    monkeypatch.setitem(_parse._CONSTRUCTOR_OF_NODE, "erfc", "no_such_constructor")
    _parse._function_table.cache_clear()
    try:
        with pytest.raises(alkahest.ParseError, match="erfc") as info:
            alkahest.parse("erfc(x)")
        assert isinstance(info.value, alkahest.AlkahestError)
        assert info.value.code == "E-PARSE-003"
    finally:
        monkeypatch.undo()
        _parse._function_table.cache_clear()
    assert alkahest.parse("erfc(x)").node()[1] == "erfc"
