#!/usr/bin/env python3
"""CI validation for the Alkahest error-code registry.

Checks:
  1. Every code in REGISTRY is used somewhere outside errors/codes.rs itself:
     in alkahest-core/src, in the bindings (alkahest-py/src, e.g. E-INTERNAL-001
     for a panic caught at the Python boundary) or in python/alkahest (e.g.
     E-TENSOR-009, raised by the pure-Python index layer). codes.rs is the
     registry, so counting it would make this check pass for every code. Codes
     registered on purpose without a use go in RESERVED_CODES with the reason.
  2. No Rust impl returns a code that is absent from REGISTRY.
  3. No PyO3 error-raise path emits E-UNKNOWN.
  4. No code is returned by two different AlkahestError impls, except for the
     handful of deliberate aliases listed in DELIBERATE_ALIASES.
  5. Every PyO3 exception class name (Py*Error) created by `create_exception!`
     in any alkahest-py/src/*.rs file has a matching Python name in
     alkahest/exceptions.py: a wrapper class, or an entry of that module's
     _NATIVE_REEXPORTS tuple (the native class re-exported as is).
  6. Every code prefix in REGISTRY is named in the user-facing subsystem table in
     docs/mdbook/src/errors.md.

Check 6 exists because a stable code is only useful if a caller can look it up. The
guarantee is "branch on `.code` instead of matching English prose", and a prefix that
appears in no user-facing table asks the caller to read `codes.rs`. Twenty-two of the
forty-nine prefixes had accumulated that way before the 3.11 audit.

Check 4 is not pedantry about tidiness. `E-ODE-021` meant "the adaptive step
size fell below the floor" in `ode::numeric` and "the point is irregular
singular" in `ode::series_solve` at the same time, for as long as both existed.
An agent told it can branch on a stable code, branching on that one, would have
read a numerical integrator giving up as a proof that no Frobenius series
exists. REGISTRY's own `no_duplicate_codes` test could not see it: the registry
listed the code once, and the second impl simply never appeared there.

Usage:
    python scripts/check_error_codes.py
Exit codes: 0 = OK, 1 = failures found.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CORE = REPO / "alkahest-core" / "src"
PY_SRC = REPO / "alkahest-py" / "src"
PY_PKG = REPO / "python" / "alkahest"
EXCEPTIONS_PY = REPO / "python" / "alkahest" / "exceptions.py"
CODES_RS = CORE / "errors" / "codes.rs"
ERRORS_MD = REPO / "docs" / "mdbook" / "src" / "errors.md"

# ---------------------------------------------------------------------------
# Parse REGISTRY from codes.rs
# ---------------------------------------------------------------------------


def parse_registry(path: Path) -> set[str]:
    text = path.read_text()
    return set(re.findall(r'"(E-[A-Z]+-\d+)"', text))


# Codes that stay in REGISTRY although no code path in alkahest-core uses them,
# with the reason. A released code is never renumbered or reused (see
# docs/mdbook/src/stability.md, "Error codes"), so retiring one means keeping
# its registry entry rather than deleting it.
RESERVED_CODES: dict[str, str] = {}

# ---------------------------------------------------------------------------
# Collect codes from Rust AlkahestError impls
# ---------------------------------------------------------------------------

# Codes deliberately returned by more than one impl, with the reason. Each is a
# case where two error *types* report the same fact and want the same Python
# class, so a caller's `except` and branch on `.code` behave identically either
# way — an alias, not a collision.
DELIBERATE_ALIASES: dict[str, str] = {
    # PuiseuxError is the series engine widened to fractional exponents, not a
    # new subsystem; it reuses SeriesError's codes so that `except SeriesError`
    # keeps covering both. See the E-SERIES block in codes.rs.
    "E-SERIES-001": "PuiseuxError reuses SeriesError's differentiation-failed code",
    "E-SERIES-002": "PuiseuxError reuses SeriesError's invalid-order code",
    "E-SERIES-003": "PuiseuxError reuses SeriesRefusal's work-ceiling code",
    "E-SERIES-007": "PuiseuxError reuses SeriesRefusal's infinite-expansion-point code",
    # Both holonomic error types report a malformed call the same way.
    "E-HOLO-004": "holonomic::ModularError and HolonomicError share InvalidInput",
}


def collect_rust_code_owners(core: Path) -> dict[str, set[str]]:
    """Map each code to the set of AlkahestError impls that can return it.

    Brace-matched rather than line-based: a code mentioned in a doc comment or a
    unit test is not a *return*, and only the impl body counts.
    """
    header = re.compile(r"impl\s+(?:crate::errors::)?AlkahestError\s+for\s+([\w:]+)\s*\{")
    code_pat = re.compile(r'"(E-[A-Z]+-\d+)"')
    owners: dict[str, set[str]] = {}

    for rs in sorted(core.rglob("*.rs")):
        text = rs.read_text(errors="replace")
        for m in header.finditer(text):
            start = m.end() - 1
            depth = 0
            end = len(text)
            for i in range(start, len(text)):
                if text[i] == "{":
                    depth += 1
                elif text[i] == "}":
                    depth -= 1
                    if depth == 0:
                        end = i + 1
                        break
            for code in code_pat.findall(text[start:end]):
                owners.setdefault(code, set()).add(m.group(1))
    return owners


def collect_rust_codes(core: Path, registry: Path = CODES_RS) -> tuple[set[str], set[str]]:
    """Return (codes mentioned in Rust sources under ``core``, e_unknown_files).

    The registry file itself is skipped: every code is written there, so
    counting it would make "this registered code is used" true by definition.
    """
    codes: set[str] = set()
    unknown_files: set[str] = set()
    code_pat = re.compile(r'"(E-[A-Z]+-\d+)"')
    unknown_pat = re.compile(r'"E-UNKNOWN"')

    for rs in core.rglob("*.rs"):
        if rs.resolve() == registry.resolve():
            continue
        text = rs.read_text(errors="replace")
        codes.update(code_pat.findall(text))
        if unknown_pat.search(text):
            unknown_files.add(str(rs.relative_to(REPO)))

    return codes, unknown_files


def collect_binding_codes(py_src: Path, py_pkg: Path) -> set[str]:
    """Codes written as string literals in the bindings and the Python package."""
    pat = re.compile(r"""["'](E-[A-Z]+-\d+)["']""")
    codes: set[str] = set()
    for f in [*sorted(py_src.glob("*.rs")), *sorted(py_pkg.rglob("*.py"))]:
        codes.update(pat.findall(f.read_text(errors="replace")))
    return codes


# ---------------------------------------------------------------------------
# Collect PyO3 exception class names from every binding file
# ---------------------------------------------------------------------------


def collect_pyo3_classes(py_src: Path) -> set[str]:
    classes: set[str] = set()
    pat = re.compile(r"create_exception!\s*\(\s*alkahest\s*,\s*(Py\w+Error)")
    for rs in sorted(py_src.glob("*.rs")):
        classes.update(pat.findall(rs.read_text(errors="replace")))
    return classes


# ---------------------------------------------------------------------------
# Collect Python class names from exceptions.py
# ---------------------------------------------------------------------------


def collect_python_classes(exceptions: Path) -> set[str]:
    """Wrapper classes defined in exceptions.py, plus its native re-exports."""
    text = exceptions.read_text()
    names = set(re.findall(r"^class\s+(\w+Error)\s*\(", text, re.MULTILINE))
    m = re.search(r"^_NATIVE_REEXPORTS\s*=\s*\((.*?)\)", text, re.MULTILINE | re.DOTALL)
    if m:
        names.update(re.findall(r'"(\w+Error)"', m.group(1)))
    return names


# Native classes deliberately given no name in exceptions.py, with the reason.
NO_PYTHON_NAME: dict[str, str] = {
    # Registered by the extension as `alkahest.ArithmeticError` (number-field
    # arithmetic, a subclass of NumberTheoryError). Binding that name in
    # exceptions.py would shadow the builtin `ArithmeticError` for anyone who
    # star-imports the module; the native class is reachable from `alkahest`.
    "ArithmeticError": "would shadow the builtin ArithmeticError",
}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    errors: list[str] = []

    registry = parse_registry(CODES_RS)
    rust_codes, unknown_files = collect_rust_codes(CORE)
    used_codes = rust_codes | collect_binding_codes(PY_SRC, PY_PKG)

    # 1. Codes in REGISTRY but not used in any Rust impl
    unused = registry - used_codes - set(RESERVED_CODES)
    for code in sorted(unused):
        errors.append(
            f"REGISTRY code {code} is used nowhere outside errors/codes.rs "
            "(alkahest-core/src, alkahest-py/src, python/alkahest); remove it if "
            "it never shipped, otherwise list it in RESERVED_CODES with the reason"
        )
    for code in sorted(set(RESERVED_CODES) - registry):
        errors.append(f"{code} is listed in RESERVED_CODES but is not in REGISTRY")
    for code in sorted(set(RESERVED_CODES) & used_codes):
        errors.append(f"{code} is listed in RESERVED_CODES but is used; drop the entry")

    # 2. Codes used in Rust but absent from REGISTRY
    unlisted = rust_codes - registry
    # Filter out codes from REGISTRY comments or test strings that happen to be in the scan
    # (all legitimate codes start with E- and are 3 parts)
    unlisted = {c for c in unlisted if re.match(r"^E-[A-Z]+-\d+$", c)}
    for code in sorted(unlisted):
        errors.append(f"Code {code} appears in Rust but is not registered in REGISTRY")

    # 3. E-UNKNOWN in any Rust file
    for f in sorted(unknown_files):
        errors.append(f"E-UNKNOWN found in {f} — every raised error must have a real code")

    # 4. One code, one meaning — no code returned by two unrelated impls.
    owners = collect_rust_code_owners(CORE)
    for code, impls in sorted(owners.items()):
        if len(impls) > 1 and code not in DELIBERATE_ALIASES:
            errors.append(
                f"Code {code} is returned by {len(impls)} different AlkahestError impls "
                f"({', '.join(sorted(impls))}) — one code must mean one thing. "
                "Renumber the block that has not shipped, or add it to "
                "DELIBERATE_ALIASES with the reason it is the same fact."
            )
    for code in sorted(DELIBERATE_ALIASES):
        if len(owners.get(code, ())) < 2:
            errors.append(
                f"{code} is listed in DELIBERATE_ALIASES but is no longer shared; "
                "drop the entry so the allowlist keeps meaning something"
            )

    # 5. PyO3 class <→ Python class coverage
    pyo3_classes = collect_pyo3_classes(PY_SRC)
    py_classes = collect_python_classes(EXCEPTIONS_PY)

    # Map Py*Error → *Error for comparison
    pyo3_bare = {c[2:] for c in pyo3_classes}  # strip "Py"
    missing_py = pyo3_bare - py_classes - set(NO_PYTHON_NAME)
    for cls in sorted(missing_py):
        errors.append(
            f"PyO3 exception Py{cls} has no matching Python name {cls} in exceptions.py "
            "(add a wrapper class, or add it to _NATIVE_REEXPORTS there)"
        )

    # 6. Every prefix is named in the user-facing table.
    prefixes = {c.rsplit("-", 1)[0] for c in registry}
    errors_md = ERRORS_MD.read_text()
    for prefix in sorted(prefixes):
        if f"{prefix}-" not in errors_md:
            errors.append(
                f"code prefix {prefix}-* is in REGISTRY but is named nowhere in "
                f"{ERRORS_MD.relative_to(REPO)} — a stable code a caller cannot look "
                "up is not much of a guarantee. Add a row to the subsystem table."
            )

    if errors:
        print("check_error_codes: FAILED")
        for e in errors:
            print(f"  ERROR: {e}")
        return 1

    print(
        f"check_error_codes: OK  "
        f"({len(registry)} registered codes in {len(prefixes)} documented prefixes, "
        f"{len(pyo3_classes)} PyO3 classes, "
        f"{len(py_classes)} Python classes)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
