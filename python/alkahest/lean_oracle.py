"""Witness oracle for the Lean tactic ``alkahest_check``.

The tactic (``lean/Alkahest/Tactic.lean``) reifies a Lean goal into the
reflective kernel's ``AExpr`` fragment and prints it as a JSON *query*::

    {"version": 1, "kind": "eq", "vars": ["x"], "hyps": [],
     "lhs": "(.add (.pow (.app .sin (.var 0)) 2) (.pow (.app .cos (.var 0)) 2))",
     "rhs": ".one"}

``kind`` is ``"eq"`` (``lhs = rhs``) or ``"deriv"`` (``lhs`` is ``F`` in
``var 0``, and the goal is ``F' = rhs``; the tactic uses it for ``HasDerivAt`` and
``deriv`` goals). :func:`lean_witness` answers it with the witness to paste as
``alkahest_check using <witness>``. The witness is untrusted data: Lean's kernel
re-checks it, and a wrong one only makes the tactic fail.

Command line (what ``set_option alkahest.oracle "python3 -m alkahest.lean_oracle"``
runs, and what ``alkahest_check?`` prints when no oracle is configured)::

    python3 -m alkahest.lean_oracle '<query>'     # or the query on stdin

prints one JSON answer: ``{"ok": true, "witness": "...", "tactic": "...",
"missing": [], "detail": null}``.
"""

from __future__ import annotations

import json
import sys
from typing import Any

__all__ = ["lean_witness", "main"]

_KINDS = ("eq", "deriv")


def _parse_query(query: str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(query, str):
        try:
            query = json.loads(query)
        except json.JSONDecodeError as e:
            raise ValueError(f"lean_witness: the query is not JSON ({e})") from None
    if not isinstance(query, dict):
        raise ValueError("lean_witness: the query must be a JSON object")
    version = query.get("version", 1)
    if version != 1:
        raise ValueError(f"lean_witness: unsupported query version {version!r}")
    kind = query.get("kind")
    if kind not in _KINDS:
        raise ValueError(f"lean_witness: 'kind' must be one of {_KINDS}, got {kind!r}")
    for key in ("lhs", "rhs"):
        if not isinstance(query.get(key), str):
            raise ValueError(f"lean_witness: '{key}' must be a string of kernel data")
    hyps = query.get("hyps", [])
    names = query.get("vars", [])
    if not all(isinstance(h, str) for h in hyps) or not all(isinstance(n, str) for n in names):
        raise ValueError("lean_witness: 'hyps' and 'vars' must be lists of strings")
    return {"kind": kind, "hyps": hyps, "vars": names, "lhs": query["lhs"], "rhs": query["rhs"]}


def lean_witness(query: str | dict[str, Any]) -> dict[str, Any]:
    """Kernel witness for an ``alkahest_check`` query.

    ``query`` is the JSON (string or dict) the Lean tactic prints:
    ``alkahest_check?`` without an oracle, or the error message of a bare
    ``alkahest_check`` whose goal needs relations. Returns a dict:

    * ``ok`` — a witness was found *and* every side condition it needs follows
      from the query's hypotheses;
    * ``witness`` — Lean source of the ``Alkahest.Kernel.Witness`` (or ``None``);
    * ``tactic`` — ``"alkahest_check using <witness>"``, ready to paste;
    * ``missing`` — side conditions (Lean notation) that the hypotheses must
      supply before the checker accepts, e.g. ``["(x : ℝ) + 1 ≠ 0"]``;
    * ``detail`` — why no witness was found (``"withheld_identity_not_reduced"``
      when the claim is false or needs a relation the solver does not know).

    Raises :class:`ValueError` for a malformed query.

    >>> from alkahest.experimental import lean_witness
    >>> q = ('{"kind": "eq", "vars": ["x"], "hyps": [], "rhs": ".one", '
    ...      '"lhs": "(.add (.pow (.app .sin (.var 0)) 2) (.pow (.app .cos (.var 0)) 2))"}')
    >>> r = lean_witness(q)
    >>> r["ok"], r["tactic"].startswith("alkahest_check using")
    (True, True)
    """
    from alkahest.alkahest import _kernel_witness

    q = _parse_query(query)
    r = _kernel_witness(q["kind"], q["hyps"], q["lhs"], q["rhs"], q["vars"])
    witness = r["witness"]
    missing = list(r["missing"])
    detail = r["detail"]
    if witness is not None and missing:
        detail = "missing_hypotheses"
    return {
        "ok": witness is not None and not missing,
        "witness": witness,
        "tactic": None if witness is None else f"alkahest_check using {witness}",
        "missing": missing,
        "detail": detail,
    }


def main(argv: list[str] | None = None) -> int:
    """``python -m alkahest.lean_oracle [query]``: answer one query (argument or stdin)."""
    args = sys.argv[1:] if argv is None else argv
    text = args[0] if args else sys.stdin.read()
    try:
        answer = lean_witness(text)
    except ValueError as e:
        answer = {"ok": False, "witness": None, "tactic": None, "missing": [], "detail": str(e)}
    sys.stdout.write(json.dumps(answer) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
