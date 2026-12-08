"""``matrix_exp`` states the hypotheses of its diagonalisable route.

``exp(A) = P·e^D·P⁻¹`` divides by ``det P``. When the eigenvector matrix ``P``
is symbolic, ``det P ≠ 0`` is a hypothesis of the answer, and it used to be
recorded only in the *inverse* channel, so ``matrix_exp_side_conditions()``
reported nothing for an answer that is undefined on ``det P = 0``.
"""

import alkahest as ak


def test_symbolic_eigenvector_determinant_is_reported():
    p = ak.ExprPool()
    a = p.symbol("a")
    out = ak.Matrix([[1, a], [0, 2]]).matrix_exp()
    conds = ak.matrix_exp_side_conditions()
    assert conds == ["a ≠ 0"], (out, conds)


def test_rational_matrix_reports_nothing():
    # det P is a closed-form non-zero number here: nothing to assume.
    ak.Matrix([[1, 2], [3, 4]]).matrix_exp()
    assert ak.matrix_exp_side_conditions() == []


def test_triangular_symbolic_states_its_gap():
    p = ak.ExprPool()
    a, b = p.symbol("a"), p.symbol("b")
    out = ak.Matrix([[a, 1], [0, b]]).matrix_exp()
    # [[e^a, (e^a - e^b)/(a - b)], [0, e^b]]: the diagonalising route, whose
    # one hypothesis is `det P != 0`. For this matrix that is the eigenvalue
    # gap, spelled through the eigenvectors: it vanishes exactly at a = b.
    conds = ak.matrix_exp_side_conditions()
    assert len(conds) == 1, (out, conds)
    assert conds[0].endswith(" ≠ 0"), conds
    lhs = ak.parse(conds[0][: -len(" ≠ 0")], p, {"a": a, "b": b})
    assert ak.is_zero(ak.subs(lhs, {b: a})) is True
    assert ak.is_zero(ak.subs(lhs, {a: p.integer(2), b: p.integer(1)})) is False
    assert str(out.get(1, 1)) == "exp(b)", out
