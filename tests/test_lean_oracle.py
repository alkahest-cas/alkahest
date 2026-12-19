"""The witness oracle of the Lean tactic ``alkahest_check`` (``alkahest.lean_oracle``).

The queries below are exactly what ``lean/Alkahest/Tactic.lean`` prints for the
goals in the comments (``alkahest_check?`` without an oracle). The Lean side of
the round trip — the tactic sending these queries to ``python -m
alkahest.lean_oracle`` and checking the answers with ``decide +kernel`` — runs in
the Lean CI job (``lean/test/TacticOracle.lean``).
"""

from __future__ import annotations

import json
import subprocess
import sys

import pytest
from alkahest.experimental import lean_witness

PYTH = {
    # Real.sin x ^ 2 + Real.cos x ^ 2 = 1
    "version": 1,
    "kind": "eq",
    "vars": ["x"],
    "hyps": [],
    "lhs": "(.add (.pow (.app .sin (.var 0)) 2) (.pow (.app .cos (.var 0)) 2))",
    "rhs": ".one",
}

PARTIAL_FRACTION = {
    # x / (x + 1) + 1 / (x + 1) = 1, with h : x + 1 ≠ 0
    "version": 1,
    "kind": "eq",
    "vars": ["x"],
    "hyps": ["(.ne (.add (.var 0) .one))"],
    "lhs": "(.add (.div (.var 0) (.add (.var 0) .one)) (.div .one (.add (.var 0) .one)))",
    "rhs": ".one",
}

TAN_DERIV = {
    # HasDerivAt (fun y => Real.tan y) (1 + Real.tan x ^ 2) x, with h : Real.cos x ≠ 0
    "version": 1,
    "kind": "deriv",
    "vars": ["x"],
    "hyps": ["(.ne (.app .cos (.var 0)))"],
    "lhs": "(.app .tan (.var 0))",
    "rhs": "(.add .one (.pow (.app .tan (.var 0)) 2))",
}


def test_pythagoras_witness_uses_the_pyth_relation():
    r = lean_witness(PYTH)
    assert r["ok"]
    assert r["detail"] is None
    assert r["missing"] == []
    assert "(.pyth " in r["witness"]
    assert r["tactic"] == "alkahest_check using " + r["witness"]
    assert r["witness"].startswith("⟨[")
    assert r["witness"].endswith("]⟩")


def test_string_and_dict_queries_agree():
    assert lean_witness(json.dumps(PYTH)) == lean_witness(PYTH)


def test_inverse_relation_and_its_hypothesis():
    r = lean_witness(PARTIAL_FRACTION)
    assert r["ok"], r
    assert "(.inv " in r["witness"]
    # Without the hypothesis the witness is the same but the checker would
    # reject it: the oracle names the side condition to add.
    r = lean_witness({**PARTIAL_FRACTION, "hyps": []})
    assert not r["ok"]
    assert r["witness"] is not None
    assert r["detail"] == "missing_hypotheses"
    assert r["missing"] == ["((x : ℝ) + (1 : ℝ)) ≠ 0"]


LOG_MUL = {
    # Real.log (x * y) = Real.log x + Real.log y, with 0 < x, 0 < y
    "version": 1,
    "kind": "eq",
    "vars": ["x", "y"],
    "hyps": ["(.pos (.var 0))", "(.pos (.var 1))"],
    "lhs": "(.app .log (.mul (.var 0) (.var 1)))",
    "rhs": "(.add (.app .log (.var 0)) (.app .log (.var 1)))",
}


@pytest.mark.parametrize(
    ("query", "relation"),
    [
        (LOG_MUL, "(.logMul "),
        (
            {
                "kind": "eq",
                "vars": ["x"],
                "hyps": [],
                "lhs": "(.app .log (.pow (.var 0) 3))",
                "rhs": "(.mul (.lit 3) (.app .log (.var 0)))",
            },
            "(.logPow ",
        ),
        (
            {
                "kind": "eq",
                "vars": ["x"],
                "hyps": ["(.pos (.var 0))"],
                "lhs": "(.app .exp (.app .log (.var 0)))",
                "rhs": "(.var 0)",
            },
            "(.expLog ",
        ),
        (
            {
                "kind": "eq",
                "vars": ["x"],
                "hyps": [],
                "lhs": "(.app .sqrt (.mul (.lit 4) (.var 0)))",
                "rhs": "(.mul (.lit 2) (.app .sqrt (.var 0)))",
            },
            "(.sqrtMul ",
        ),
    ],
)
def test_log_exp_and_sqrt_relations(query, relation):
    r = lean_witness(query)
    assert r["ok"], r
    assert relation in r["witness"]


def test_log_of_a_product_reports_its_side_conditions():
    # `logMul` needs both factors nonzero: without hypotheses they are missing.
    r = lean_witness({**LOG_MUL, "hyps": []})
    assert not r["ok"]
    assert r["detail"] == "missing_hypotheses"
    assert sorted(r["missing"]) == ["(x : ℝ) ≠ 0", "(y : ℝ) ≠ 0"]


def test_derivative_query_differentiates_with_the_kernels_D():
    r = lean_witness(TAN_DERIV)
    assert r["ok"], r
    # log needs x ≠ 0 whatever the witness: reported, not assumed
    r = lean_witness(
        {
            "kind": "deriv",
            "vars": ["x"],
            "hyps": [],
            "lhs": "(.app .log (.var 0))",
            "rhs": "(.inv (.var 0))",
        }
    )
    assert not r["ok"]
    assert r["missing"] == ["(x : ℝ) ≠ 0"]


def test_false_claims_get_no_witness():
    r = lean_witness({**PYTH, "rhs": "(.lit 2)"})
    assert r == {
        "ok": False,
        "witness": None,
        "tactic": None,
        "missing": [],
        "detail": "withheld_identity_not_reduced",
    }
    r = lean_witness({**TAN_DERIV, "rhs": "(.app .tan (.var 0))"})
    assert not r["ok"]
    assert r["witness"] is None


@pytest.mark.parametrize(
    "bad",
    [
        "not json",
        "[1, 2]",
        {"kind": "limit", "lhs": ".one", "rhs": ".one"},
        {"kind": "eq", "lhs": 1, "rhs": ".one"},
        {"kind": "eq", "lhs": ".one", "rhs": ".one", "hyps": [3]},
        {"version": 2, "kind": "eq", "lhs": ".one", "rhs": ".one"},
    ],
)
def test_malformed_queries_raise(bad):
    with pytest.raises(ValueError):
        lean_witness(bad)


def test_unparsable_kernel_data_is_a_detail_not_a_crash():
    r = lean_witness({"kind": "eq", "lhs": "(.app .gamma (.var 0))", "rhs": ".one"})
    assert not r["ok"]
    assert r["detail"] == "withheld_query_unparsable"


def test_command_line_round_trip():
    q = json.dumps(PYTH)
    for args, stdin in (([q], None), ([], q)):
        out = subprocess.run(
            [sys.executable, "-m", "alkahest.lean_oracle", *args],
            input=stdin,
            capture_output=True,
            text=True,
            check=True,
        )
        ans = json.loads(out.stdout)
        assert ans == lean_witness(PYTH)
    out = subprocess.run(
        [sys.executable, "-m", "alkahest.lean_oracle", "{"],
        capture_output=True,
        text=True,
        check=True,
    )
    ans = json.loads(out.stdout)
    assert ans["ok"] is False
    assert "not JSON" in ans["detail"]
