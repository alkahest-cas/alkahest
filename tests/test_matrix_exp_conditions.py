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


def test_putzer_route_unchanged():
    p = ak.ExprPool()
    a, b = p.symbol("a"), p.symbol("b")
    ak.Matrix([[a, 1], [0, b]]).matrix_exp()
    # The eigenvalue gap, as before; nothing from an inverse is added.
    assert ak.matrix_exp_side_conditions() == ["(a + (b * -1)) ≠ 0"]
