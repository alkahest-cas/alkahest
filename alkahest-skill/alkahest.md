# Alkahest Agent Skill

Use this skill whenever you are writing Python code that uses the `alkahest` library, or Rust code using the `alkahest-cas` crate.

## Official links

- **Repository:** [github.com/alkahest-cas/alkahest](https://github.com/alkahest-cas/alkahest)
- **Website:** [alkahest-cas.github.io/](https://alkahest-cas.github.io/)
- **Documentation:** [alkahest-cas.github.io/docs/](https://alkahest-cas.github.io/docs/)
- **API reference:** [alkahest-cas.github.io/docs/api/)
- **Playground:** [alkahest-cas.github.io/playground/](https://alkahest-cas.github.io/playground/)
- **RL environment:** [Prime Intellect Environments Hub](https://app.primeintellect.ai/dashboard/environments/alkahest/alkahest-symbolic-integration) (`alkahest/alkahest-symbolic-integration`)
- **Further reading:** [`ARCHITECTURE.md`](https://github.com/alkahest-cas/alkahest/blob/main/ARCHITECTURE.md), [`CONTRIBUTING.md`](https://github.com/alkahest-cas/alkahest/blob/main/CONTRIBUTING.md), [`TESTING.md`](https://github.com/alkahest-cas/alkahest/blob/main/TESTING.md), [`examples/`](https://github.com/alkahest-cas/alkahest/tree/main/examples/)

## Install

**Requirements:** Python **3.10–3.14** ([PyPI](https://pypi.org/project/alkahest/) `requires-python`).

```bash
pip install alkahest
```

**RL environments** (symbolic integration tasks for Prime Intellect / veRL): Python **≥ 3.10** required.

```bash
pip install "alkahest[rl]"
```

For an isolated environment (recommended when juggling versions or building from source):

```bash
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
python -m pip install -U pip
pip install alkahest
```

macOS support is **Apple Silicon only (macOS 11+)**; Intel Macs (x86_64) are not supported — there is no wheel, and a source build for that target refuses with `alkahest supports macOS on Apple Silicon only; Intel Macs are not supported`.

Default PyPI wheels (Linux x86_64 and aarch64, macOS 11+ arm64, Windows x86_64) ship the **vendored egglog** e-graph backend (`egraph`), the **Gröbner solver** (`groebner` — so `alkahest.solve`, Diophantine, homotopy and related APIs work out of the box), the **Cranelift JIT** (`cranelift`, since 3.6.0 — so `jit_is_available()` is `True` on a plain `pip install alkahest`), and **`parallel`** (since 3.8.0 — the sharded `ExprPool`, parallel F4, and the `*_par` entry points are genuinely multi-core). They do **not** include the LLVM JIT (`jit`); for that use a **PyTorch-style** opt-in wheel (separate artifact / index), not the default PyPI resolver path. On any other platform (Intel macOS, musl Linux) `pip install alkahest` compiles the source distribution, which needs a Rust toolchain and FLINT ≥ 3.3 and has only `egraph` and `groebner`: no JIT, no `parallel`.

Note that the Cargo `default` feature set (`egraph`, `groebner`) is narrower than what release CI builds into the published wheels (`egraph`, `groebner`, `cranelift`, `parallel`). A plain `cargo build` or `maturin develop` therefore has **no** JIT and **no** threads unless you pass `--features "cranelift parallel"`. Never infer the active feature set from the version number — probe it:

```python
import alkahest as ak
caps = ak.capabilities()
caps["features"]["cranelift_jit"]   # True on default wheels, False in a bare source build
caps["features"]["parallel"]        # likewise
ak.jit_is_available()
```

### Opt-in Linux wheels: `+jit` and `+full` (PyTorch-style)

Since 3.6.0 the default wheel already has a JIT (Cranelift), and since 3.8.0 it also has `parallel`, so `+jit` / `+full` now buy you only the **LLVM** backend — not "JIT vs no JIT" and no longer "threads vs no threads". Most agent code does not need them.

**Why a separate index or direct wheel URL:** feature-heavy wheels use a PEP 440 **local version** (for example `3.8.0+jit` or `3.8.0+full`). Those builds **must not** be mixed into the main PyPI project’s simple API for the same reason PyTorch publishes CUDA wheels on `download.pytorch.org`: otherwise `pip install alkahest` could resolve a `+jit` / `+full` build as “newer” than `3.8.0` and pull LLVM (or a much larger binary) when you wanted the default wheel.

There is **no** `pip install alkahest[jit]` / `alkahest[full]` that swaps the native extension: **pip extras only add Python dependencies**, not alternate binaries for the same wheel slot.

**Until a dedicated PEP 503 simple index is published**, tagged releases attach Linux **`linux_x86_64`** wheels on [GitHub Releases](https://github.com/alkahest-cas/alkahest/releases) (CI builds them on `ubuntu-22.04`, not the manylinux image used for default wheels). Pick the `.whl` whose tags match your Python (`cp311`, etc.) and **`linux_x86_64`**.

| Local version | Cargo features | When to use |
|---------------|----------------|-------------|
| `+jit` | `egraph groebner jit parallel` | LLVM CPU JIT in place of Cranelift; everything else matches the default wheel. |
| `+full` | `egraph groebner jit parallel` | Identical to `+jit` since `parallel` moved into the default wheel. |

Direct-install examples (adjust tag and filename after checking the release assets):

```bash
pip install "https://github.com/alkahest-cas/alkahest/releases/download/v3.8.0/alkahest-3.8.0+full-cp311-cp311-linux_x86_64.whl"
pip install "https://github.com/alkahest-cas/alkahest/releases/download/v3.8.0/alkahest-3.8.0+jit-cp311-cp311-linux_x86_64.whl"
```

These wheels vendor LLVM (for JIT) and related `.so` files under `site-packages/alkahest.libs/`. If `import alkahest` fails with a missing `libffi-*.so` or `libLLVM-*.so`, prepend that directory to `LD_LIBRARY_PATH` (or install matching system packages).

If your client chokes on `+` in the URL, use percent-encoding (`3.8.0%2Bfull` in the filename segment).

After installing `+jit` or `+full`, `capabilities()["features"]["llvm_jit"]` should be `True` (`jit_is_available()` is already `True` on the default wheel via Cranelift, so it does not distinguish the builds — check `llvm_jit`, which is the only remaining difference; `parallel` is `True` in all three). Gröbner-backed APIs such as `alkahest.solve` are available in **all** wheels (including the default PyPI wheel) since `groebner` became a default feature.

*macOS and Windows `+jit` / `+full` wheels are not produced in CI yet (LLVM / MSYS2 constraints); use [building from source](#from-source) there.*

**Target layout (roadmap):** a small **extra index** URL (PEP 503) hosting only `+jit` / `+full` wheels, mirroring PyTorch’s `--extra-index-url` workflow:

```bash
pip install 'alkahest==3.10.0+full' --extra-index-url https://EXAMPLE/alkahest-extras/simple
```

### From source

Required to enable optional features (`jit`, `cuda`, `parallel`) or for development. The `groebner` and `egraph` features are already built into default wheels; a source build inherits them automatically. Prerequisites:

- **Rust** stable ≥ 1.76 and nightly:
  ```bash
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
  rustup toolchain install nightly
  ```
- **uv** (recommended Python tool manager): `curl -LsSf https://astral.sh/uv/install.sh | sh`
- **LLVM 21**: `apt install llvm-21 libllvm21 llvm-21-dev` / `brew install llvm@21`
  (`apt install llvm-21-dev` needs the upstream repository on Debian/Ubuntu (`apt.llvm.org`; Ubuntu 24.04's own universe stops at 19) — `https://apt.llvm.org/llvm.sh 21` sets it up. Fedora/RHEL 10 ship it as `llvm-devel`.)
- **FLINT ≥ 2.9** (includes GMP and MPFR): `apt install libflint-dev` / `brew install flint`

```bash
# Install dev tools (maturin, pytest, ruff, ty, …) without building the Rust extension:
uv sync --no-install-project --group dev
# Build and install the extension into the project venv:
uv run maturin develop --manifest-path alkahest-py/Cargo.toml --release --features "parallel egraph jit groebner"
```

Without `uv`, install maturin directly and run the same develop command:

```bash
pip install maturin
maturin develop --manifest-path alkahest-py/Cargo.toml --release --features "parallel egraph jit groebner"
```

Optional Cargo features: `parallel` (sharded pool + parallel F4 + `numpy_eval_par`), `egraph` (vendored egglog backend; **default** in PyPI wheels), `groebner` (Gröbner solver + Diophantine + homotopy; **default** in both the Rust crate and PyPI wheels), `cranelift` (pure-Rust Tier-1 JIT; **shipped in PyPI wheels** but *not* in the Cargo `default` set — pass it explicitly in a source build), `jit` (LLVM JIT), `cuda` (NVPTX codegen — needs LLVM 21 with the NVPTX target), `groebner-cuda` (CUDA Macaulay-matrix kernel — needs only `cudarc`).

**GPU:** neither CUDA feature is in any published wheel, so `pip install alkahest` has
no GPU support. On a `--features cuda` source build, `ak.compile_cuda(expr, [x, y])`
returns a `CudaCompiledFn` with `.ptx` / `.n_inputs` / `.call_batch([xs, ys])`; the
name does not exist otherwise, so branch on
`ak.capabilities()["features"]["cuda"]` rather than calling it and catching
`AttributeError`. There is **no** `features["groebner_cuda"]` key: the CUDA
Macaulay-matrix kernel has no Python binding at all, so the bit could neither
be confirmed nor refuted from Python and was removed in contract v3. Nothing
about `solve` changes on a `--features groebner-cuda` build.

### Rust crate

`alkahest-cas` is also published on [crates.io](https://crates.io/crates/alkahest-cas) ([docs.rs](https://docs.rs/alkahest-cas)) for use directly from Rust without a Python runtime:

```toml
[dependencies]
alkahest-cas = "3"

# groebner is included by default; add other optional features as needed:
# alkahest-cas = { version = "3", features = ["parallel", "egraph"] }
```

**System prerequisites** (same libraries as the Python build — must be present before `cargo build`):

```bash
# Debian / Ubuntu
sudo apt-get install -y libflint-dev libgmp-dev libmpfr-dev

# macOS
brew install flint
```

The `jit` feature additionally requires LLVM 21 dev headers (`apt install llvm-21-dev` / `brew install llvm@21`). A self-contained runnable example is in [`examples/rust_quickstart/`](https://github.com/alkahest-cas/alkahest/tree/main/examples/rust_quickstart/).

---

## Core mental model

Every expression lives in an **`ExprPool`** (a hash-consed DAG). You must create a pool before making any symbolic expression. **Python `int` and `float` literals work in arithmetic** (`x + 1`, `x * 2.5`, `x**2`); use `pool.rational(p, q)` for exact rationals and `pool.integer(n)` when you need an explicit `Expr` constant (e.g. for APIs that only accept `Expr`).

```python
import alkahest as ak
from alkahest import sin, cos, exp, log, sqrt, diff, integrate, simplify, simplify_trig

caps = ak.capabilities()  # probe the installed native build once per session
features = caps["features"]  # includes llvm_jit, cranelift_jit, cuda, and parallel

pool = ak.ExprPool()
x = pool.symbol("x", ak.Domain.Real)   # or domain="real"
y = pool.symbol("y")   # ambient context(domain=…) if one is open, else Domain.Real

expr = x**2 + 1          # int literals in +, -, *, **, / are fine
half = pool.rational(1, 2)  # exact rationals: pool.rational, or fractions.Fraction(1, 2)
alt = (-1)**x * 2**x     # Python numbers on either side, including as the base
h = pool.rational(1, 2) ** x  # exact base 1/2 on every Python (0.5 ** x is a float base)
# Fraction(1, 2) ** x: exact base on Python 3.12+, but the FLOAT base 0.5 on 3.10/3.11
```

Arithmetic operators (`+`, `-`, `*`, `**`, `/`) are all overloaded on `Expr` — use them freely. Python `int`s and `Fraction`s are coerced **exactly** (to integer / rational nodes) on either side of an operator (one exception: a `Fraction` *base* of `**` on Python 3.10/3.11, where `Fraction.__pow__` hands Alkahest `float(a)` — write `pool.rational(p, q) ** x`), as function arguments (`ak.sin(2)`, `ak.sqrt(2)`, `ak.exp(1)`) and as `Matrix` entries (`ak.Matrix([[1, 2], [3, 4]])`); a `float` stays a float node (no false exactness).

**SymPy-style first reach.** `ak.pi`, `ak.E` (`exp(1)`), `ak.I` and `ak.oo` are the constants; `ak.factor(e)` factors over ℤ (numerator and denominator, multivariate) and returns an `Expr` product; `ak.expand(e)` multiplies out completely (no size cap, unlike `simplify_expanded`); `ak.binomial(n, k)` / `ak.factorial(n)` are exact for integers and gamma ratios otherwise. A call with **no** `Expr` argument (`ak.sin(2)`, `ak.pi`, `ak.parse("x + 1")`, `ak.symbol("x")`, an all-number `Matrix`) uses the active `ak.context(pool=...)` pool, else the process-wide `ak.default_pool()`. Closed default-pool values (`ak.pi / 2`, `ak.sqrt(2)`) mix into any pool — `x + ak.pi` works for `x` from your own pool — while expressions with free symbols never cross pools (`E-POOL-001`).

**`pool.symbol("pi")` is a variable, not π.** It prints as `pi` but `simplify(sin(pool.symbol("pi")))` stays `sin(pi)`. The constants are `pool.pi()`, `pool.E()`, `pool.euler_gamma()`, `pool.catalan()`, `pool.golden_ratio()`, `pool.glaisher()` (or `ak.parse("pi", pool)`). Code emitters treat it as an ordinary variable named `pi`: `emit_c_expr(e, [p])` declares `double pi`, `to_sympy` gives `Symbol("pi")` (π itself is `sympy.pi`).

`DerivedResult`, `Expr` and `Matrix` pickle (and so go through `multiprocessing.Pool.map`); results come home to the pool they were sent from.

### Expression representations

| Type | Description |
|---|---|
| `Expr` | Generic hash-consed symbolic expression |
| `UniPoly` | Dense univariate polynomial (FLINT-backed) |
| `MultiPoly` | Sparse multivariate polynomial over ℤ |
| `MultiPolyFp` | Sparse multivariate polynomial over 𝔽ₚ (modular arithmetic) |
| `RationalFunction` | Quotient of polynomials with GCD normalization |
| `ArbBall` | Real interval with rigorous error bounds (Arb) |

Representation types are explicit — no silent performance cliffs. Conversion between them is always an opt-in call (`UniPoly.from_symbolic(...)`, etc.).

---

## Return type: `DerivedResult`

**Most** top-level operations return a `DerivedResult` — but not all. Check before
you reach for `.value`:

| Operation | Returns |
|---|---|
| `diff`, `integrate`, `simplify*`, `sum_*`, `product_*`, `resultant`, … | `DerivedResult` |
| `limit` | `DerivedResult` — read `.value` |
| `series` | `Series` object — **no `.value`**; `.expr` keeps the `O(...)`, `.truncated()` drops it |
| `solve` | `list[dict[Expr, Expr]]` (or `GroebnerBasis`) |
| `evaluate` | `EvaluationResult` |
| `real_roots` | `list[RootInterval]` |
| `symbolic_grad` | `list[Expr]` |

`DerivedResult` fields:

| Attribute | Type | Description |
|-----------|------|-------------|
| `.value` | `Expr` | The result expression |
| `.steps` | `list[dict]` | Rewrite log; each step has `"rule"`, `"before"`, `"after"` keys |
| `.verification` | `dict` | Evidence status, emitted artifact format, external-check status, and side conditions |
| `.certificate` | `str \| None` | Generated Lean 4 `.lean` source; generation is not Lean proof checking |
| `to_lean(result)` | `str` | Same as `.certificate`, but raises `CertificateUnavailableError` (E-CERT-001) instead of returning `None`/`""`; also accepts `Expr` (runs `simplify` first) |
| `.to_dict(mode=…)` / `.to_json(mode=…)` | `dict` / `str` | Versioned envelope with a `"kind": "alkahest.derived_result"` discriminator. `mode="compact"` drops step `before`/`after` text and shortens keys, but **never** hides `verification["status"]` and never includes Lean source. Use this to carry a result out of a pool's lifetime, and in agent context windows. |

```python
caps = ak.capabilities()
if not caps["groebner"]:
    # Select a non-Gröbner strategy before calling solve().
    pass

result = diff(sin(x**2), x)
print(result.value)   # 2*x*cos(x^2)
print(result.steps)   # list of rewrite-rule dicts
evidence = result.verification
if evidence["status"] == "certificate_available":
    print(result.certificate)  # Lean source; check it with Lean separately
```

For indefinite integrals, distinguish `"exactly_verified"` (the symbolic
derivative residual is zero) from `"numerically_checked"` (the integration
gate passed floating-point samples only). Never treat the latter as an exact
or Lean-checked proof.

### Lean certificate coverage

`.certificate` is Lean 4 source against Mathlib, and against the repository's
`Alkahest.Kernel` library when `certificate_status["path"]` is `"kernel"` (the
default for integrals; `set_lean_certificate_mode("tactic")` needs only Mathlib).
alkahest **generates** it but does not run Lean, so "certificate available" ≠ "proved". Run `lake build` on it
yourself if you need the proof checked.

| Operation | Certificate |
|---|---|
| `diff` | Yes — chain rule, log/sqrt/tan, quotient |
| `integrate` (indefinite) | Yes |
| `integrate` (definite) | Yes, **since 3.8.0** (Mathlib FTC / interval-integral lemmas); **since 3.16.0** by the reflective kernel first (`defint_sound`), improper and singular integrals withheld |
| exp/log identities | Yes, assumption-gated |
| `diff` of a `Piecewise` | Yes, one `deriv` statement per branch on its open region (conditions `x ⋈ c`) |
| `resultant` | Yes, `Matrix.det` of the Sylvester matrix, up to 7×7 |
| `zeilberger` | Yes, `to_lean(cert)` / `cert.to_lean()`: the telescoping identity for any `F` with the summand's shift relations |

Certificates that do not typecheck are **withheld** rather than emitted broken, so
`.certificate is None` means "no proof available", not "proof failed silently".
Because coverage is version-dependent, always branch on the value rather than
assuming it is present:

```python
r = integrate(x**2, x, pool.integer(0), pool.integer(1))
if r.certificate is not None:
    Path("cert.lean").write_text(r.certificate)
```

---

## Simplification

```python
from alkahest import (
    simplify,            # general algebraic simplification
    simplify_trig,       # sin²+cos²=1, sin(-x)=-sin(x), …
    simplify_log_exp,    # log(exp(x))=x, exp(log(x))=x, …
    simplify_expanded,   # expand and collect
    simplify_with,       # simplify with a custom RewriteRule list
    simplify_par,        # parallel simplification (thread-pool)
    simplify_egraph,     # e-graph (egglog) simplification
    simplify_egraph_with,# e-graph with custom EgraphConfig
    collect_like_terms,  # x+x+2x → 4x
    poly_normal,         # normalize to polynomial form (raises ConversionError if not poly)
)

r = simplify(x + 0)                        # → x (algebraic rules)
r = simplify_trig(sin(x)**2 + cos(x)**2)  # → 1  (trig identities — use this, not simplify)
r = simplify_log_exp(log(exp(x)))          # → x
r = collect_like_terms(x + x + 2*x + y)   # → 4*x + y
```

**Simplifier choice:** `simplify` is a general algebraic rewriter; it does **not** rewrite `sin²+cos²` to `1` inside a larger expression — use `simplify_trig` (or `simplify_egraph`) for that. For `log`/`exp` laws, use `simplify_log_exp`. Every entry point folds special values (`cos(pi) → -1`, `gamma(1/2) → sqrt(pi)`, `sqrt(2)**2 → 2`, `exp(-x)*exp(x) → 1`, `sin(n*pi) → 0` for `Domain.Integer` n) and turns any sum that is identically zero into `0`.

**Zero tests — never compare `str(r) == "0"`:** `is_zero(e)` → `True` (proved symbolically), `False` (proved non-zero, possibly by a rigorous ball at a sample point) or `None` (undetermined). `equals(a, b)` returns a `ZeroTest` with `.value`, `.status` (`proved_zero` / `proved_nonzero` / `probably_zero` / `unknown`) and `.method`; `probably_zero` is numeric evidence only and has `.value is None`. Both take `assumptions=` and respect symbol domains.

```python
is_zero(sin(x)**2 + cos(x)**2 - 1)        # True
is_zero(sqrt(x**2) - x)                    # False  (x real: disproved at x < 0)
equals(exp(2*x), exp(x)**2).status         # 'proved_zero'
```

**Non-smooth functions:** `diff`/`diff_forward`/`symbolic_grad` of `abs`, `sign`, `floor`, `ceil`, `round`, `min`, `max` give the a.e. derivative (`d|x| = sign(x)`, `floor' = 0`, `min`/`max` -> `Piecewise`) and state the kink set in `result.side_conditions` (e.g. `["x != 0"]`). `rewrite_piecewise(e)` lowers `abs`/`sign`/`min`/`max`/`heaviside` to `Piecewise`. `integrate` of such integrands (or any `Piecewise` with polynomial conditions in the variable, no parameters, factors of degree <= 2) splits at the exact breakpoints and returns a continuous `Piecewise` antiderivative: `integrate(abs(x), x, -1, 2)` is `5/2`.

**Real form:** `to_real_form(e, assumptions=None)` turns `exp(±iθ)` pairs into `cos`/`sin`, `√(negative)` into `i·√(positive)` and `√(4a²)` into `2|a|` (`2a` under `a >= 0`), returning the real part only when the imaginary part is *proved* zero (else `e` unchanged). `matrix_exp`, `dsolve` and `inverse_laplace_transform` already apply it, so oscillatory/biexponential results evaluate in real mode, the JIT and C.

```python
to_real_form((exp(sqrt(-4*w**2*t**2)/2) + exp(-sqrt(-4*w**2*t**2)/2))/2)   # cos(w*t)
```

### Assumptions gate the conditional rewrites

`simplify_log_exp(log(exp(x)))` → `x` is unconditionally valid, so it always fires.
The **reverse** direction is not: `exp(log(x)) = x` only holds for `x > 0`, so it
stays unevaluated unless positivity is known. This is a deliberate refusal, not a
missing rule — do not work around it by string-rewriting the result.

Two ways to supply the fact:

```python
from alkahest import Assumptions, Domain

# 1. Declare it on the symbol
xp = pool.symbol("xp", Domain.Positive)
simplify_log_exp(exp(log(xp))).value      # → xp

# 2. Pool-scoped assumption context
asm = Assumptions(pool)                    # takes the pool
asm.refine(pool.gt(x, pool.integer(0)))    # add a predicate
simplify_log_exp(exp(log(x)), assumptions=asm).value   # → x
asm.predicates                             # attribute, not a method
```

Only positive and non-zero facts authorize conditional rewrites; other predicates
are recorded for contradiction detection.

`simplify_egraph` / `simplify_egraph_with` run egglog e-graph saturation — use when algebraic rewriting is insufficient.

```python
from alkahest import EgraphConfig, HAS_EGRAPH

if HAS_EGRAPH:
    cfg = EgraphConfig(node_limit=50_000, iter_limit=20)
    r = simplify_egraph_with(expr, cfg)
```

---

## Differentiation

### Undefined functions `f(t)` — Euler–Lagrange, `a(t)` metrics, `y(t)` ODEs

`q = pool.func("q", [t])` (any name with no built-in meaning) is an arbitrary
smooth function: `diff(q, t).value` is `Derivative(q(t), t)` (chain rule per
argument; `diff_forward`/`symbolic_grad` agree). `euler_lagrange(L, [q1, q2], t)`
→ EOMs `d/dt ∂L/∂q̇ − ∂L/∂q`; `functions_to_symbols(eoms, [q1, q2], t)` →
`(exprs, {node: symbol})` with `q1`, `q1_dot`, `q1_ddot` for `solve`;
`subs(e, {q: sin(t)})` or `replace_function(e, q_of_x, body)` instantiate and
differentiate; `dsolve(eq, t, y)` takes `y = pool.func("y", [t])` with no
`derivs`. `parse` needs the function declared: `{"q": q}`. Numeric eval refuses
(`E-EVAL-005`) until a definition is substituted.

### `diff` vs `symbolic_grad` vs `grad` (keep these names)

| API | Input | Output | When to use |
|-----|--------|--------|-------------|
| **`diff`** | one `Expr`, one variable | `DerivedResult` (`.value`, `.steps`) | Single derivative; need derivation log |
| **`symbolic_grad`** | one `Expr`, `list[Expr]` vars | `list[Expr]` | All partials of one expression at once |
| **`grad`** | `TracedFn` from `@trace` | `GradTracedFn` → floats at a point | JAX-style pipeline; compose with `jit` |

Do **not** pass an `Expr` to `grad` — use `symbolic_grad` or `diff`. Do **not** pass a `TracedFn` to `symbolic_grad`.

```python
from alkahest import diff, diff_forward, symbolic_grad, jacobian

# Single variable + step log
d = diff(sin(x**2), x)          # DerivedResult; d.value = 2*x*cos(x^2)

# Forward-mode AD (cross-check)
d_fwd = diff_forward(x**2, x)

# All partials of one Expr (no TracedFn)
grads = symbolic_grad(x**2 + y**2, [x, y])  # list[Expr]: [2*x, 2*y]

# Vector-valued → matrix
J = jacobian([x**2 + y, sin(x)*y], [x, y])
entry = J.get(row, col)  # Expr
```

---

## Integration

```python
from alkahest import integrate, IntegrationError

# Basic rules
r = integrate(x**2, x)    # DerivedResult; r.value = x^3/3
r = integrate(sin(x), x)  # → -cos(x)
r = integrate(exp(x), x)  # → exp(x)
r = integrate(x**-1, x)   # → log(x)

# Rational functions — full Risch: Hermite + Rothstein–Trager + arctan + RootSum
r = integrate(pool.integer(1) / (x**2 - pool.integer(1)), x)
# → ½·(log(x−1) − log(x+1))

r = integrate(pool.integer(1) / (x**2 + pool.integer(1)), x)
# → arctan(x)

r = integrate(pool.integer(1) / (x + pool.integer(1))**2, x)
# → −1/(x+1)   (Hermite reduction for repeated factor)

# Degree-≥3 denominator → RootSum (Lazard–Rioboo–Trager)
r = integrate(pool.integer(1) / (x**3 - pool.integer(3)*x + pool.integer(1)), x)
# r.value is a RootSum node: Σ_{P(c)=0} c·log(gcd_x(numer − c·denom', denom))

# Rational coefficient × exp (rational Risch DE)
r = integrate((x - pool.integer(1)) / x**2 * exp(x), x)
# → exp(x)/x

# Integrands whose antiderivative is a named special function return it
integrate(exp(x) / x, x).value        # → Ei(x)
integrate(sin(x) / x, x).value        # → Si(x)

# Proven non-elementary integrals with no special-function form raise E-INT-004
try:
    integrate(exp(x**2), x)            # Gaussian — non-elementary
except IntegrationError as e:
    print(e.code)         # E-INT-004
```

**Symbolic parameters / unnormalised integrands** (after 3.12.0): on a decline,
`integrate` expands powers of sums, merges `exp(a)·exp(b)`, combines `x·x^(n−1)`,
then integrates termwise — `x**n*exp(-k*x)`, `x**n*exp(a*x)*sin(w*x)`,
`1/(k**2+m**2)`, `1/(a*x**2+b)` all work with symbolic `k, a, w, …`. Divisions by
a parameter and an unknown-sign discriminant (`4ac−b² > 0` for the `atan` form) are
listed in `r.verification["side_conditions"]`. `integrate(f, x, 0, oo)` of
`Σ c·x^p·exp(-α·x)` gives `Σ c·Γ(p+1)/α^(p+1)` when `α > 0` is known (Positive symbol
or `assumptions`), e.g. `exp(-y/2)/sqrt(y)` → `√(2π)`; unknown sign → `E-INT-001`.

**Trig substitutions are continuous on ℝ** (after 3.12.0): antiderivatives from
`t = tan(x/2)` / `t = tan x` (used for `R(sin x, cos x)`, including `1/(1+sin²x)`-type
integrands invariant under `x ↦ x+π`) are corrected so they are valid on every interval
where the integrand is continuous — remaining jumps at the tangent's poles are cancelled
exactly by a `J·x/T − (J/2π)·atan2(sin φ, cos φ)` term (log step
`int_continuous_step_correction`). Definite integrals across such points (or across a
zero of an `atan(N/D)` denominator) are corrected by counting branch crossings
(exact `±π` each) and cross-checked against quadrature; `∫ cot(x)**(p/q)` goes through
`cot u = tan(π/2 − u)`.

**Exact definite elliptic integrals** (after 3.12.0): `integrate(R(x)/sqrt(P), x, a, b)`
with `P` a cubic/quartic whose roots are all rational (written factored or expanded),
`R` rational with rational poles off `[a, b]`, and `[a, b]` (bounds rational or `±oo`)
inside one interval where `P > 0`, returns an exact combination of
`EllipticF/E(asin(√y), m)`, `EllipticK/E(m)` and `EllipticPi(n, φ, m)` with rational
`m, n, y` (log step `elliptic_legendre_reduction`), e.g.
`∫_0^1 dx/√(x(1−x)(2−x)) = √2·K(1/2)`. Divergent ends, poles on the interval and
non-split radicands decline to the other routes. Large `RootSum` log parts
(degree ≥ 8) are now checked with 256-bit roots, and the Lazard–Rioboo–Trager log
argument comes from the subresultant chain, so
`∫ (x⁷+3x²−1)/(x¹⁵+x⁴+2x+1)² dx` returns a verified `RootSum` in about a second.

**The non-elementary output basis carries *exact* constants** (since 3.11). `erf`,
the Fresnel pair and their coefficients used to be interned as `f64` nodes, so
`∫exp(−x²)dx` came back as `0.8862269254527579·erf(x)` and nothing downstream could
put `√π/2` back — `√(π/2)/√(2π)` is exactly `1/2` and is nothing at all once one side
is a float, so every closed form built on top of these stopped closing:

```python
integrate(exp(-x*x), x).value      # (1/2)·√π·erf(x)      — not 0.886…·erf(x)
integrate(sin(x*x), x).value       # √(2/π)⁻¹·S(√(2/π)·x)  — not 1.2533…·S(0.79…)
```

A coefficient the *caller* wrote as a float stays a float (`∫exp(−0.5·x²)dx` keeps its
`0.5`) — no false exactness. If you have pinned a printed form from an older release,
re-read it.

---

## Limits and series

Both take `point` as an **`Expr`** (a Python `0` raises `TypeError`). `limit` returns a
`DerivedResult` (read `.value`); `series` returns a `Series`, which has no `.value`.

```python
from alkahest import limit, series

limit(sin(x) / x, x, pool.integer(0)).value        # → 1
limit(pool.integer(1) / x, x, pool.integer(0), dir="+")   # one-sided

s = series(exp(x), x, pool.integer(0), 4)          # → Series
s.expr        # ((1 * 1) + (x * 1) + (1/2 * x^2) + (1/6 * x^3) + O(x^4))
s.truncated() # → Expr, same sum without the O(x^4) term — feed this to eval_expr
```

`Series` has one attribute, `.expr`, which retains the `O(...)` term, and one
method, `.truncated()`, which drops it (SymPy's `removeO()`). `eval_expr`,
`simplify` and `diff` all refuse a bare `O(x**n)`, so `.truncated()` is what
you want whenever the series is an input to something else.

A **removable singularity** at the expansion point is expanded, not refused:
`series(sin(x)/x, x, pool.integer(0), 4)` is `1 - x**2/6 + O(x**4)`, and
`series(1/sin(x), ...)` gives the Laurent series `x**-1 + x/6 + O(x)`. A branch
point (`sqrt(x)`), a logarithmic singularity (`log(x)`) or an essential one
(`exp(1/x)`) has no Laurent expansion at all and raises `SeriesError` with code
`E-SERIES-004` — never a `Series` whose coefficients evaluate to `NaN`.

At `pool.pos_infinity()` / `pool.neg_infinity()` the expansion is in powers of
`1/x` (SymPy's convention): `series(1/x + 1/(x**2+1), x, pool.pos_infinity(), 4)`
is `x**-1 + x**-2 + O(x**-4)`. No Laurent expansion in `1/x` (`exp(x)`, `log(x)`,
`sqrt(x)`) raises `E-SERIES-007`; use `experimental.asymptotic_expand` there.

### Fractional exponents: `experimental.puiseux_series`

A **branch point** is the one of those three that has an expansion `series` cannot
hold. `sqrt(x) = x**(1/2)` is a *Puiseux* series — fractional exponents on a
`(1/e)Z` lattice — and `Series` is a bare expression with no ramification index to
report, so it lives in a sibling entry point rather than widening `series`:

```python
from alkahest.experimental import puiseux_series

px = puiseux_series(sqrt(sin(x)), x, pool.integer(0), 5)
px.ramification                                   # 2
px.valuation                                      # Fraction(1, 2)
[(str(e), str(c)) for e, c in px.terms]
# [('1/2', '1'), ('5/2', '-1/12'), ('9/2', '1/1440')]
px.evidence["conclusive_rungs"]                   # >= 1, always
```

`order` means what it means for `series`: every term with exponent `< order` is
present and the remainder is `O(h**order)`. For a *pole* it is sharper than
`series` — `puiseux_series(1/sin(x), x, 0, 4)` keeps `7*x**3/360` where `series`
stops at `O(x)`. Where both apply the coefficients are identical.

Three things an agent should know:

1. **Every returned expansion has been verified.** The residual of each truncation
   is measured against the original function at points approaching the expansion
   point and its decay exponent compared against the first omitted term's; where
   the shape allows, `S**e` is also compared exactly against `f**e`. `.evidence`
   reports what ran. One that could not be confirmed raises `E-SERIES-006` rather
   than being returned with a caveat — treat that as a refusal, not a bug.
2. **`E-SERIES-005` is a permanent refusal, not a budget one.** `log(x)` and
   `sqrt(x)*log(x)` need a Puiseux-*log* (transseries) representation that does not
   exist here — a truncated Puiseux answer for `sqrt(x)*log(x)` would be **wrong**,
   not coarse. `exp(1/x)` and `sin(1/x)` are essential singularities. A ramification
   index past what the verifier can discriminate is refused with the same code.
3. **`x ** Fraction(1, 3)` *is* `x**(1/3)`.** `Expr.__pow__` used to coerce its
   exponent through `f64`, so a non-dyadic fraction arrived as a binary rational
   with a `2**54` denominator and was refused rather than rounded. Exact Python
   numbers now reach the pool exactly — `Fraction`, `decimal.Decimal` and an int
   of any width — so `puiseux_series(sin(x) ** Fraction(1, 3), ...)` expands with
   ramification 3. A `float` exponent is still a float node.

For asymptotics and multivariate limits, see `experimental.asymptotic_expand` and
`experimental.multilimit`.

---

## Logic and real quantifier elimination

```python
from alkahest import And, Or, Not, Exists, Forall, decide, satisfiable, CadError

# Predicates come from the pool, not Python comparison operators
pos = pool.gt(x, pool.integer(0))
lt1 = pool.lt(x, pool.integer(1))
# pool.ge, pool.le, pool.pred_eq, pool.pred_ne, pool.pred_and, pool.pred_or,
# pool.pred_not, pool.pred_true, pool.pred_false

satisfiable(And(pos, lt1))     # {'x': '1/2'} — witness as a rational string
                               # False if unsat, True if sat without a witness,
                               # None if the fragment is unsupported

decide(Forall(x, pool.ge(x**2, pool.integer(0))))   # (True, None)
# decide takes ONE bound symbol (not a list) and returns (truth, witness_or_none)
# ...OR RAISES CadError. See below — this is not an optional detail.

# Cylindrical algebraic decomposition primitives
from alkahest import cad_project, cad_lift
```

### Propositional logic: n-ary connectives, minimisation, BDDs

```python
ak.And(a, b, c); ak.Or(...); ak.Xor(...); ak.Implies(a, b); ak.Equivalent(...); ak.ITE(c, t, e)
ak.simplify_logic(f, form="auto"|"dnf"|"cnf", dontcare=None, exact=None)  # exact ≤ 12 vars
ak.minimize_logic(f).exact          # False → heuristic cover (>12 vars); exact=True refuses E-LOGIC-004
ak.minimize_logic([f1, f2, ...])    # multi-output: shared product terms; .exprs/.terms (distinct)/.shared_terms/.exact; ≤64 outputs
ak.to_cnf(f); ak.to_dnf(f); ak.to_nnf(f)   # distribution; > 100k terms → E-LOGIC-003
g = ak.bdd(f, order=None, max_nodes=None, auto_reorder=None)  # & | ^ ~, restrict, exists, forall, sat_count, to_expr
g.reorder()                         # Rudell sifting; meaning unchanged, order/node_count shrink (auto at 50k nodes unless order= given)
ak.equivalent(f, g, method="auto"|"truth_table"|"bdd"|"sat", counterexample=False)
ak.truth_table(f)                   # [((False, False), v), ...]
```
`And`/`Or` flatten, dedupe and sort canonically. Relations are opaque atoms for
normal forms/minimisation; `equivalent` with relations refuses (E-LOGIC-002)
rather than answer "not equivalent". A BDD past `max_nodes` or the active
Budget raises (`E-LOGIC-003` / `BudgetExceededError`) — multiplier middle bits
blow up under every order; use `method="sat"` for those miters.

### `decide` is NOT complete — it refuses (`E-CAD-001`)

Always wrap `decide` in `try/except ak.CadError`. It covers polynomial bodies over ℚ in
**at most two real variables** with a quantifier prefix of **at most two**; anything
outside that raises `E-CAD-001`. Inside the fragment there is a second refusal that
matters more:

The CAD sample set is made of rational points. For a **strict** atom (`<`, `>`) that is
complete, because strict solution sets are open. For a **non-strict** atom (`=`, `≠`,
`≤`, `≥`) the solution set can be a single boundary point, and if that point is
irrational it is never sampled. Rather than report an unsatisfiability it never checked
there — which via `∀x. φ ≡ ¬∃x. ¬φ` would become a proof of a *false universal theorem* —
`decide` refuses.

```python
# rational double root at x = -2/3: found exactly, real verdict
body = pool.gt((pool.integer(3)*x + pool.integer(2))**pool.integer(2), pool.integer(0))
decide(Forall(x, body))                      # (False, None)

# irrational double root at ±sqrt(2): refuses
irr = pool.gt((x**pool.integer(2) - pool.integer(2))**pool.integer(2), pool.integer(0))
try:
    decide(Forall(x, irr))
except CadError as e:
    print(e.code)                            # E-CAD-001
```

Rules for agents:

- **`E-CAD-001` means "undecided", never "false".** Do not report it to the user as a
  disproof, and do not record it as a closed branch in a search.
- **Witnesses are verified.** `(True, {...})` means the point was substituted back and
  checked. `∃x. 3x−2=0` → `(True, {'x': '2/3'})`; `∃x. x²=2` → `(True, None)`, because no
  *rational* witness exists. A `None` witness with a `True` verdict is normal, not a bug.
- **Mixed alternation refuses more often.** `∀x∃y. p > 0` is decided via `¬∃x∀y. p ≤ 0`,
  and De Morgan turns a strict body non-strict.
- **Both 3.7 bugs here were silent errors.** Through 3.7, `∀x. (3x+2)² > 0` returned
  `True` (it is false at `x = −2/3`), and existential witnesses were interval midpoints
  that did not satisfy the sentence. If you have `decide` results from 3.7, re-run them.

On a curved set (disk, sphere, `h = 0`), use `prove_nonneg_on(f, vars, [g, ...],
equalities=[h, ...], level=k)`: a Putinar certificate `f = σ₀ + Σσᵢgᵢ + Σλⱼhⱼ`
(`kind == "putinar"`, `cert.multipliers` lists each σ as rational squares). `E-SOS-002`
means raise `level` (the message says whether the set is provably bounded);
`E-SOS-003` carries `exc.witness`, an exact point of the set with `f < 0`.

Escalation when `decide` refuses: `sos_decompose` / `prove_nonneg` for a positivity
certificate, `alkahest.smt` (z3's `nlsat` is complete over the reals), or
`bound_on_box` / `verified_sign` if a rigorous statement over a box is enough.

**Check that route before you build the workload: `ak.bounds_supported(expr)`.** The
validated-bounds entry points (`bound_on_box`, `verified_integral`,
`verified_no_roots`, `verified_sign`) reach the elementary fragment only — `sin`, `cos`,
`tan`, `exp`, `log`, `sqrt`, `abs`, the inverse-trig and hyperbolic functions
(including `asinh`/`acosh`/`atanh`), plus `erf`/`erfc`, `bessel_j0`/`bessel_j1`,
`gamma`, `digamma`, `trigamma`, `lambert_w`, `fresnels`/`fresnelc` and `dilog` — and
refuse everything else with `E-VALIDATED-001`: the elliptic integrals,
`floor`/`ceil`, and the two-argument `atan2`.
**`capabilities()["primitives"][i]` carries this as `taylor_model`; do not read
`numeric_ball` as the coverage flag** — it is pointwise ball arithmetic, it is `True`
for `floor` and `ceil`, and it says nothing about whether a bound can be
certified. `bounds_supported` answers for a whole
expression without running anything, and names the blocking functions:

```python
answer = ak.bounds_supported(ak.floor(x) * x)
bool(answer), answer.functions   # (False, ['floor'])
```

A `True` means "not `E-VALIDATED-001`"; a bad box can still refuse with
`E-VALIDATED-003` (domain violation) or `-004` (non-finite enclosure).

**Rigorous ODE enclosures: `ak.verified_ode(rhs, vars, t, y0, t_span)`** (interval
Taylor series + Picard–Lindelöf a-priori enclosure + Lohner QR). `y0` entries are floats
or `(lo, hi)` boxes; the result's `.enclosures` / `.enclosure(t)` provably contain the
solution. `rhs` may use `+ * /`, powers, `exp log sqrt sin cos tan sinh cosh tanh atan`.
It refuses instead of guessing: `E-VALIDATED-006` near a blow-up (`y' = y**2` at `t → 1`)
or non-Lipschitz point, `-007` enclosure too wide, `-008` step limit (stiff problems).
Use `experimental.ode_integrate_rk45` for a fast estimate, this for a statement.

**`E-SOS-002` from that escalation is `unknown`, not "not SOS".** The SOS search covers
an LP-representable subcone of the PSD cone at one `basis_degree` (one `level` for
Handelman), so a refusal is compatible with `p` being SOS outside that subcone, SOS at a
higher degree, *or* non-negative without being SOS (Motzkin, Choi–Lam, Robinson all
refuse this way). Retry with a higher `basis_degree` / `level`, or fall back to `decide`
or `smt`; do not report it as a disproof and do not close the branch. `E-SOS-003` — which
carries a witness point where `p < 0` — is the only SOS refutation.

---

## Substitution and pattern matching

```python
from alkahest import subs, match_pattern, make_rule

# Substitute: values may be Expr, DerivedResult, or Python int/float (coerced to Expr)
result = subs(expr, {x: 2, y: cos(x)})

# Pattern matching
# Pattern *arguments are `Expr`, not strings.* Any symbol in the LHS acts as a
# wildcard that binds to whatever subterm appears in that position.
a = pool.symbol("a")
rule = make_rule(sin(a) ** 2 + cos(a) ** 2, pool.integer(1))
simplified = simplify_with(expr, [rule])
```

---

## Polynomial types (FLINT-backed)

All polynomial types are explicit opt-in — no silent performance cliffs.

```python
from alkahest import UniPoly, MultiPoly, RationalFunction

# Dense univariate polynomial
p = UniPoly.from_symbolic(x**3 + pool.integer(-2)*x + pool.integer(1), x)
p.degree           # 3
p.coefficients()   # [1, -2, 0, 1]  (constant first)
# `UniPoly` has no numeric-eval method.  Its full surface is:
#   from_symbolic, from_coefficients, coefficients, degree, is_zero, gcd, factor_z
# To evaluate numerically, evaluate the original `Expr` instead:
eval_expr(x**3 + pool.integer(-2) * x + pool.integer(1), {x: 2.0})   # 5.0

# GCD
a = UniPoly.from_symbolic(x**2 + pool.integer(-1), x)
b = UniPoly.from_symbolic(x + pool.integer(-1), x)
a.gcd(b)           # x - 1

# Sparse multivariate polynomial (over ℤ)
mp = MultiPoly.from_symbolic(x**2 * y + x * y**2, [x, y])
mp.total_degree    # 3

# Rational function (GCD-normalized automatically)
rf = RationalFunction.from_symbolic(x**2 + pool.integer(-1), x + pool.integer(-1), [x])
# rf displays as x + 1
```

---

## Polynomial system solver / Gröbner basis

The `groebner` Cargo feature is **included in all PyPI wheels** since 2.3.1 (it is a default feature). No special build flag or `ImportError` guard needed — `solve`, `GroebnerBasis`, and related APIs are available after a plain `pip install alkahest`.

```python
from alkahest import solve, solve_numerical, GroebnerBasis, GbPoly

# solve(equations, vars, *, numeric=False, method="groebner")
# - method="groebner" (default): Lex/triangular path. Each finite solution is a dict
#   mapping variable Expr → Expr (symbolic), or float/complex if numeric=True
#   (complex roots are kept; a value with a free parameter stays a symbolic Expr and
#   solve_side_conditions() says so — E-SOLVE-006 only on the homotopy fallback).
# - interval=(a, b) with numeric=True: every real root of ONE equation in [a, b],
#   certified (see nsolve all_in); E-SOLVE-012 if the list can't be proved complete.
# - Free symbols omitted from vars are parameters (e.g. solve([x**2 - y], [x]) → ±√y).
# - method="homotopy": numerical continuation in ℂⁿ; dict values are float.
# - If the ideal is underdetermined / not zero-dimensional finite, Groebner mode may
#   return a GroebnerBasis instead of a list of dicts.
solutions = solve(
    [x**2 + y**2 + pool.integer(-1), y + pool.integer(-1)*x],
    [x, y],
)
for s in solutions:
    xv, yv = s[x], s[y]

# Certified enclosures / residuals: solve_numerical(eqs, vars, ...)
```

**Degree ≥ 3.** A univariate with rational coefficients (directly, or as the Lex
tail of a system) is factored over ℚ; each irreducible factor is solved by formula
(degree ≤ 2), by an even / palindromic / pure-cubic reduction to radicals
(`x**4 + 1`, Legendre `P₄`, `x**3 - 2`), or as an exact **`RootOf(f, k)`**.
Parametric univariates are factored over ℚ[params] (`s**3 - a*s**2 - s + a` →
`a, ±1`); an irreducible parametric factor of degree ≥ 3 still raises `E-SOLVE-002`.
Repeated roots are listed once.

```python
solve([s**3 + 6*s**2 + 11*s + 6], [s])   # → s = -1, -2, -3
solve([x**5 - x - 1], [x])               # → RootOf(x^5 - x - 1, 0) … RootOf(x^5 - x - 1, 4)
r = root_of(x**3 - x - 1, x, 0)          # build one directly (E-SOLVE-008 on bad input)
eval_expr(r, {})                         # 1.3247179572447… (real roots)
interval_eval(r, {}, 300)                # rigorous 300-bit enclosure
evaluate(root_of(x**3 - x - 1, x, 1), {}, mode="complex")  # non-real roots
```

`RootOf` index order: real roots ascending, then non-real roots by real part, then
imaginary part. A `RootOf` has no free symbols (it stores its polynomial's
coefficients), so `diff` gives 0 and `subs` leaves it alone. `eigenvals` uses the same
machinery for degree-≥4 factors, and factors a symbolic characteristic polynomial
over ℚ[params] first (SEIR Jacobians, Hückel chains). For a **rational** matrix,
`eigenvects` / `diagonalize` / `jordan_form` handle `RootOf` eigenvalues exactly (elimination
in the number field ℚ(α); entries are polynomials in the `RootOf`), and `matrix_exp` of `A`
or `A*t` returns `RootSum` terms over degree-≥3 factors (real, `eval_expr` reads them).
Symbolic entries with a `RootOf` spectrum still refuse. `parse(str(r)) == r`:
`parse("RootOf(x^3 - x - 1, 0)", pool)` (or `RootOf(p, var, k)`; the variable is local).

**Symbolic parameters and declared domains.** Parametric solutions are generic and
checked: each tuple is substituted back (residual must be identically zero), factored
equations are solved factor by factor, so `solve([a*x - b*x*y, -c*y + d*x*y], [x, y])`
→ `(0, 0)`, `(c/d, a/b)` with `solve_side_conditions()` → `['b ≠ 0', 'd ≠ 0']`; a
positive-dimensional answer (`x*(y-a) = x*(y-b) = 0`) is a `GroebnerBasis`. An unknown
declared `Positive`/`NonNegative`/`NonZero`/`Integer` gets no value outside it
(`xp + 3` → `[]`, `xp**2 - 4` → `2`); undecided membership is listed (`'a > 0'`).
`Domain.Real` is the default, so complex roots still need `domain="real"` to drop.

**Rational equations** (`method="groebner"` only). Equations may be ratios of
polynomials in the unknowns, which is the form nodal analysis produces — no need to
clear `1/R` by hand:

```python
solve([(Vo - Vin)/R1 + Vo*s*C], [Vo])     # → [{Vo: Vin*(1 + R1*C*s)**-1}]
alkahest.solve_side_conditions()          # → ['(1 + (R1 * C * s)) ≠ 0', 'R1 ≠ 0']
```

Clearing a denominator is not an equivalence — `N/D = 0` means `N = 0 and D != 0` — so
roots at a pole are excluded again: `solve([x/(x-1) - 1/(x-1)], [x])` is `[]`, not
`x = 1`; `solve([1/x], [x])` is `[]`; `solve([x*x/x], [x])` is `[]` (`0/0` at `x = 0`);
and `solve([1/(1/x - 1)], [x])` is `[]` (`1/x` has no value at `x = 0`). Where the
condition still mentions a free parameter the question is undecidable and the root is
returned under a `≠ 0` hypothesis listed by `solve_side_conditions()` — read it, and
treat an unstated condition as absent rather than assumed. `1/(x - x)` raises
`E-SOLVE-005`. `method="homotopy"` and `solve_numerical` remain polynomial-only
(`E-SOLVE-001`).

**Beyond polynomials.** Only the unknowns must be polynomial: `sin(q1)`,
`cos(q1 - q2)`, `sqrt(a)` are coefficients, so `solve(eom, [qdd1, qdd2])` solves
multibody equations of motion for the accelerations (every answer is substituted back;
one that relies on a hidden identity such as `sin² + cos² = 1` is refused). One equation
in one unknown also solves when it reduces by logs (`ka*exp(-ka*t) - ke*exp(-ke*t)` →
`log(ke/ka)/(ke - ka)` under `ke/ka > 0`; `2**x = 5`), in Lambert-W form
(`x*exp(a*x) = b`, `a*x + b*log(x) = c`, Michaelis–Menten, `x**x = c`; when there are
two real roots both come back, `lambert_w(c)` and `lambert_wm1(c)` — `W₋₁`, also
`lambert_w(x, k=-1)`), and for `sin`/`cos`/`tan` of an affine argument, as the
whole periodic family in an integer symbol `k` (`asin(c) + 2πk`, `π − asin(c) + 2πk`;
`numeric=True` gives the `k = 0` members). Equations *polynomial* in `sin`/`cos`/`tan`
of multiples of one angle also solve (`2*sin(x)**2 = 1` → `π/4 + πk`, `-π/4 + πk`;
`sin(x) = cos(x)` → `π/4 + πk`; `sin(2x) = cos(x)`; `sqrt(3)*sin(x) + cos(x) = 1`),
as do systems where an unknown occurs only inside one `exp`/`log`/`sin`/`cos`/`tan`/`b**(…)`
(`exp(x) + y = 3, exp(x) - y = 1`). Solutions are real; pass `domain="complex"` (or use
a complex unknown) for `exp(x) = c` → `log(c) + 2*pi*I*k`. Read the hypotheses
(`k ∈ Integer`, `c > 0`, `a ≠ 0`, `c + exp(-1) > 0`) from `solve_side_conditions()`.

**No closed form → `nsolve`.** `nsolve(eq, x, bracket=(a, b))` (Brent), `x0=...`
(Newton) or `all_in=(a, b)` (every real root in the interval) — e.g. implied volatility
`nsolve(bs_price(sigma) - p, sigma, bracket=(1e-3, 5))`. Each `NumericRoot` has
`value`, `enclosure` and `status`: `"verified"` = exactly one root in `[lo, hi]`, proved
in ball arithmetic; `"exists"`; `"heuristic"` (bare iterate). `all_in` returns a
`RootIsolation` (`roots`, `unresolved`, `complete`) — trust the list only when
`complete`. `solve([eq], [x], numeric=True, interval=(a, b))` is the same isolation as
dicts. Errors: `E-SOLVE-009` (free parameter, no sign change), `E-SOLVE-012` (no
convergence / incomplete).

### Coefficient fields for elimination: `Q(params)` (M9, experimental)

`GroebnerBasis.compute(polys, vars, params=[...])` puts the listed symbols in the **coefficient field** instead of the ring — they never enter the monomial order or generate S-pairs. This is the difference between eliminating states from `Q[states, Y, params]` and `Q(params)[states, Y]`: for a differential-elimination / structural-identifiability problem (states eliminated from an ODE model's jet equations, rate constants left symbolic), the parametric route can be an order of magnitude faster and produce far fewer basis generators than treating the parameters as ring variables — see `docs/mdbook/src/solving.md` for measured numbers on a worked example.

```python
gb = alkahest.GroebnerBasis.compute([a*x - y, x + y - one], [x, y], params=[a])
type(gb)                       # ParametricGroebnerBasis (alkahest.experimental)
[g.to_expr() for g in gb]      # coefficients are rational functions of a

gb.conditions()                # [a + 1] — hypersurfaces the basis assumed non-zero
gb.is_regular_at([-1])         # False
gb.specialize([3])             # ordinary GroebnerBasis over Q
gb.specialize([-1])            # raises ParamGroebnerError, code "E-PARAMGB-004"
```

**The basis is generic, not universal.** A leading coefficient in `Q(params)` can be non-zero as a rational function and still vanish at a specific parameter point; `conditions()` reports that locus (sufficient, not necessary — it can flag a point that turns out fine, never miss one that is genuinely wrong), and `specialize` refuses on it rather than returning something that is not a basis. Reads back the same way `GroebnerBasis` does — `ParametricGbPoly.to_expr()` / `.terms()`, `ParametricGroebnerBasis.to_exprs()` — so nothing here is write-only. `eliminate(vars)` has the same `Lex`-eliminated-variables-first contract and refuses to eliminate a coefficient-field parameter. `alkahest.experimental.ParametricGroebnerBasis.compute(polys, vars, params, order=None)` is the equivalent direct constructor. Requires `--features groebner` (default in all PyPI wheels); the class itself is experimental.

## Linear and integer programming (exact, certified)

`linprog(c, A_ub, b_ub, A_eq, b_eq, bounds, sense="min")` uses SciPy's calling convention but solves **exactly over ℚ** (Bland's-rule simplex) and returns `LPResult` with a certificate for its status: `optimal` → `x`, `fun`, duals `ineqlin`/`eqlin`/`lower`/`upper` (SciPy `marginals` signs); `infeasible` → `farkas` weights; `unbounded` → `x` plus `ray`. `res.verify()` re-checks it. Inputs must be `int`/`Fraction`/`"p/q"`/rational `Expr` — **a float raises `E-LP-002`**; `±inf` is accepted only in `bounds`. Default bounds `(0, None)`.

```python
r = alkahest.linprog([3, 5], A_ub=[[1, 0], [0, 2], [3, 2]], b_ub=[4, 12, 18], sense="max")
r.x, r.fun, r.ineqlin          # ([2, 6], 36, [0, Fraction(3, 2), 1])
m = alkahest.milp([10, 13, 7, 8], A_ub=[[4, 6, 3, 5]], b_ub=[12], bounds=(0, 1), sense="max")
m.x, m.fun, m.gap              # ([1, 0, 1, 1], 25, 0)
alkahest.linprog_expr(3*x + 2*y, [p.le(x + y, p.integer(4)), p.ge(x, p.integer(0)), p.ge(y, p.integer(0))], [x, y], sense="max")
```

`milp(..., integrality=None, max_nodes=100000)` (default: all integer) is branch and bound with gap exactly 0 when it returns `optimal`. **`E-LP-005` (node cap) and `BudgetExceededError` are refusals**: they carry `.incumbent` (feasible, *unproven*), `.incumbent_fun` and `.bound`. `linprog_expr` treats variables as **free** unless constrained; non-affine → `E-LP-003`, strict `<` → `E-LP-004`; `integer=True` or a variable list makes it a MILP.

`linprog(..., method="auto"|"dense"|"revised", basis=prev)` — revised simplex (sparse, exact eta-file factorisation; auto above 12 rows) and warm starts from `prev.basis` (dual simplex after an RHS change / added row; `res.warm_started`). `milp` adds root Gomory mixed-integer cuts (`cut_rounds=8`, `max_cuts=200`, listed in `res.cuts`, each valid at every integer point; `cut_rounds=0` disables). `linprog_parametric(c, ..., c_theta=… | b_ub_theta=…/b_eq_theta=…, theta_range=(lo, hi))` → `ParametricLPResult`: exact `breakpoints`, `regions` (affine `value`/`x`/duals as `(a, b)` = a + θ·b, verified for all θ in each region), `value_at(θ)`, `status_at(θ)`; `linprog_expr(..., parameter=t)` does the same from expressions. θ in the constraint matrix / non-linear / in both objective and RHS → `E-LP-007`.

---

## JIT compilation and numeric evaluation

```python
from alkahest import compile_expr, eval_expr, CompiledFn, CompileCache, jit_is_available

jit_is_available()   # True on current default PyPI wheels (Cranelift ships by
                     # default since 3.6.0); False only for a source build
                     # without `cranelift`/`jit`.  Always probe, never assume.

# Compile (Cranelift on default wheels; LLVM with --features jit; tree-walking
# interpreter if the build has neither)
f = compile_expr(x**2 + pool.integer(1), [x])   # CompiledFn
f([3.0])          # → 10.0   (list in, *scalar float* out — not a list)
f.n_inputs        # 1

# Memoize repeated compilations within a session
cache = CompileCache()
f = cache.compile(x**2, [x])   # signature is (expr, inputs) — no pool argument
print(cache.stats())   # hits, compiles, hit_rate

# Interpreter (no JIT)
val = eval_expr(x**2 + y, {x: 3.0, y: 1.0})  # float

# Unified evaluation API — returns an EvaluationResult, not a bare float.
# Prefer this when you need to know *how* the number was produced.
r = ak.evaluate(x**2 + pool.integer(1), {x: 3.0})
r.value                     # 10.0
r.status                    # "ok"
r.backend                   # "interpreter_f64" | JIT / ball backends
r.is_enclosure              # False for f64; True when a rigorous ball was used
r.enclosure                 # ArbBall when is_enclosure
r.achieved_precision_bits
r.reason                    # why a backend was declined / downgraded

# Complex mode follows principal branch cuts
ak.evaluate(sqrt(x), {x: -1.0}, mode="complex")

# Vectorised evaluation (DLPack): NumPy, JAX, PyTorch CPU tensors, etc.
import numpy as np
from alkahest import numpy_eval, numpy_eval_par

xs = np.linspace(0, 1, 1_000_000)
ys = numpy_eval(f, xs)        # ndarray; much faster than a Python loop
ys = numpy_eval_par(f, xs)    # multi-core; requires the parallel feature (on in every wheel)
# Piecewise (and every expression in a build without a JIT) runs on the block
# interpreter: blocks of points, branches as a masked select, same bits as f([x]).

# Several outputs in one pass (gradients, Jacobians): shared subexpressions once
g = compile_expr(ak.symbolic_grad(U, [x, y]), [x, y])   # CompiledVecFn
g([1.0, 2.0])                 # -> [dU/dx, dU/dy] (a list)
numpy_eval(g, xs, ys)         # ndarray of shape (2, len(xs))
```

`compile_expr` refuses, rather than returning NaN everywhere: a free symbol missing from
the input list (`E-JIT-005`) and a function with no numeric implementation — an undefined
`f(x)` or a `Derivative` of one (`E-JIT-006`). A real value reached through complex
intermediates (`cos(t·√ω²)` at `ω² < 0`, Cardano with three real roots, ZOH) is returned,
not NaN: a NaN point is re-evaluated in complex arithmetic and its real part returned when
the imaginary part is zero within the rounding bound (also `eval_expr`, `numpy_eval`, emitted
C). NaN / `E-EVAL-009` means "not real here" (`log(-1)`, `sqrt(-2)`). Batch evaluation runs one native loop
over the arrays in place; expect roughly NumPy/`lambdify` speed single-threaded.

**`parallel` is `True` in the default PyPI wheel** (Linux, macOS and Windows), so `*_par`
really is multi-core there. But it is not a Cargo *default*: on a source build that did
not pass `--features parallel`, every `*_par` entry point (`numpy_eval_par`,
`simplify_par`) still exists and silently falls back to its single-threaded counterpart —
correct results, **no speedup**, no warning. Never claim a parallel speedup, and never
benchmark `*_par` against its sequential twin, without checking first:

```python
ak.capabilities()["features"]["parallel"]   # True on PyPI wheels
```

If it is `False`, you are on a source build; rebuild with `--features parallel`.

**A `CompiledFn` cannot cross threads.** `compile_expr` returns an object pinned to
its creating thread (it owns JIT code pages), so calling `numpy_eval` *or*
`numpy_eval_par` on it from another `threading.Thread` raises
`pyo3_runtime.PanicException: ... is unsendable, but sent to another thread`. This is
not about `parallel` — plain `numpy_eval` is refused the same way — and
`PanicException` derives from `BaseException`, not `Exception`, so a worker wrapped in
`except Exception:` will not catch it. Call `compile_expr` inside each thread. The
`ExprPool` and the expressions themselves are shareable; only the compiled function is
not. `numpy_eval_par` already fans out internally, so in most cases you do not want
threads of your own at all.

---

## trace / grad / jit (JAX-style transforms)

Here **`grad`** means “gradient of a **traced** function”, not `symbolic_grad`. For partials of a bare `Expr`, use **`symbolic_grad(expr, [x, y])`** (see [Differentiation](#differentiation)).

```python
import alkahest as ak

pool = ak.ExprPool()
x, y = pool.symbol("x"), pool.symbol("y")

# Expr-level partials (no @trace):
partials = ak.symbolic_grad(x**2 + ak.sin(y), [x, y])  # list[Expr]

@ak.trace(pool)
def energy(x, y):
    return x**2 + ak.sin(y) * ak.exp(x)

# energy is a TracedFn
print(energy.expr)          # symbolic expression
print(energy(1.0, 0.0))     # numeric float
print(energy.symbols)       # [x, y]

# grad = gradient of TracedFn (GradTracedFn), not symbolic_grad
grad_energy = ak.grad(energy)
gs = grad_energy(1.0, 0.0)     # [∂/∂x, ∂/∂y] as floats

fast = ak.jit(energy)          # CompiledTracedFn
fast_grad = ak.jit(ak.grad(energy))  # compiled GradTracedFn
```

Non-decorator variant: `ak.trace_fn(fn, pool)`.

---

## Code emission

```python
from alkahest import horner, emit_c, to_stablehlo

poly = pool.integer(1) + pool.integer(2)*x + pool.integer(3)*x**2
print(horner(poly, x))                        # Horner-form Expr
c_code = emit_c(poly, x, "x_var", "f")       # C function string
stablehlo = to_stablehlo(sin(x)+exp(y), [x,y], fn_name="my_fn")  # StableHLO text
# erf/gamma/lambert_w/asinh/user functions raise AlkahestError E-STABLEHLO-001 (never '')

# General expressions → C99 (<math.h>), with CSE shared across all outputs:
src = emit_c_expr(sin(pi*x) + x**2, x)                 # pi -> 3.141592653589793 literal
src = emit_c_vec([C] + grad + hess, [S, K, r, s, T])   # void eval_vec(..., double *out)
# heaviside/sign/min/max/Piecewise -> ternaries; lambert_w -> emitted static helper.
# Integer-order bessel_j/y/i/k, digamma, trigamma, polygamma(0|1), dilog, EllipticK/E (complete),
# fresnels/fresnelc, Ei/li/Si/Ci/Shi/Chi -> emitted static C99 helpers (~1e-15 vs mpmath).
# a+b shared by a+b+c and a+b+d is computed once (re-associated: a few ulps vs eval_expr).
# Refusals: AlkahestError E-CODEGEN-001 (no C lowering: diracdelta, airy, zeta, polylog, non-integer bessel order, …),
#           -002 (O(x), quantifiers), -003 (free symbol not in vars).
```

---

## Interval / ball arithmetic (Arb)

```python
from alkahest import ArbBall, interval_eval

ball = ArbBall(1.0, 1e-10)         # centre ± radius
result = interval_eval(sin(x), {x: ball})  # rigorous enclosure
result.mid_exact(), result.rad_exact()  # full-precision Fractions (.mid/.rad are rounded f64); also mid_str(), to_mpf()
```

The mapping values must be `ArbBall` objects — a `(centre, radius)` tuple raises
`TypeError`.

### Real roots, resultants, and stability

```python
from alkahest import real_roots, refine_root, resultant, subresultant_prs, routh_hurwitz

ivs = real_roots(x**2 - pool.integer(2), x)   # [RootInterval(-2, -1), RootInterval(1, 2)]
refine_root(x**2 - pool.integer(2), ivs[1], x)  # ArbBall(1.414214 ± 1.11e-16)
# signature is (poly, interval, var) — the interval comes second

resultant(x**2 - pool.integer(1), x - pool.integer(1), x)   # DerivedResult
subresultant_prs(...)                                       # subresultant chain

# Parametric Routh–Hurwitz: symbolic stability conditions
a = pool.symbol("a")
routh_hurwitz(x**3 + a*x**2 + pool.integer(3)*x + pool.integer(1), x)
# {'degree': 3, 'first_column': [1, a, (-1 + (a * 3)), 1],
#  'condition': ((a > 0) ∧ ((-1 + (a * 3)) > 0))}
```

`real_roots` returns isolating intervals, **not** floats — refine them to the
precision you need instead of assuming a numeric answer.
Under `context(budget=Budget(wall_ms=..., max_bytes=...))` it stops with `BudgetExceededError` (`E-BUDGET-*`) instead of exhausting memory on very high-degree input.

### Sparse polynomial algorithms

`gcd_sparse`, `sparse_interp`, `sparse_interp_univariate`, `factor_univariate_mod_p`,
`primary_decomposition`, `radical`, `triangularize`, `rosenfeld_groebner`, and
`diophantine` are all top-level exports for large / structured polynomial work.
`diophantine` on `x² − D·y² = N` returns one solution class; `pell_classes(D, N)` returns
every class (`{'unit', 'negative_unit', 'classes': [(x, y), …]}`): all solutions are
`±(x_c + y_c√D)·(ux + uy√D)^k`.

---

## Symbolic matrices

```python
from alkahest import Matrix, jacobian

R = Matrix.from_rows([
    [cos(x), pool.integer(-1)*sin(x)],
    [sin(x), cos(x)],
])
R.rows            # 2
R.cols            # 2
R.shape()         # (2, 2) — a method, not a property
R.get(0, 1)       # Expr
R.to_list()       # list[list[Expr]]
```

### Arithmetic

`*` is the **matrix product** (SymPy convention), not elementwise — use `hadamard`
for elementwise. Since 3.8.0:

```python
A * B             # matrix product (same as A.multiply(B))
A * k, k * A      # scalar multiply when the operand is a scalar Expr
A ** n            # matrix power, non-negative integer n
A.multiply(B)     # explicit matrix product
A.scalar_mul(k)   # explicit scalar multiply
A.hadamard(B)     # elementwise product
```

### Decompositions and spectral data

```python
R.det()                   # symbolic determinant
R.trace()                 # Expr
R.rank()                  # int  (may raise E-LINALG-010 — see below)
R.transpose()             # Matrix
R.inverse()               # Matrix (E-MAT-003 if proven singular, E-MAT-004 if undecidable)
R.rref()                  # list[list[Expr]] — reduced row echelon form
R.nullspace()             # basis of the kernel (may raise E-LINALG-010)
R.column_space(), R.row_space()

R.eigenvals()             # dict: eigenvalue Expr → algebraic multiplicity
R.eigenvects()            # list of (eigenvalue, multiplicity, eigenvectors)
R.jordan_form()
R.characteristic_polynomial_lambda_minus_m()   # (poly, lambda_symbol)

R.lu(), R.qr(), R.cholesky()
R.matrix_exp()            # symbolic matrix exponential
R.simplify()              # simplify every entry
```

Some methods have narrower domains than the rest and raise rather than guess —
handle the error instead of assuming they apply:

| Method | Raises when | Code |
|---|---|---|
| `diagonalize()` | matrix is defective (fewer independent eigenvectors than the multiplicity) | `E-EIGEN-005` |
| `minimal_polynomial()` | entries contain free symbols | `E-LINALG-004` |
| `rational_canonical_form()` | any entry is not a rational constant | `E-LINALG-009` |
| `rank()`, `rref()`, `nullspace()`, `eigenvects()`, `jordan_form()` | an entry's vanishing can be proven **neither** zero nor non-zero | `E-LINALG-010` |
| `inverse()` | the determinant's vanishing cannot be decided | `E-MAT-004` |

So `minimal_polynomial` and `rational_canonical_form` are **numeric-matrix only**;
for symbolic matrices use `characteristic_polynomial_lambda_minus_m` or
`jordan_form`.

### The three-valued zero test (new in 3.8)

Elimination needs to know whether a pivot is zero. Alkahest's answer is three-valued —
*proven zero*, *proven non-zero*, *undecidable* — and the third case **refuses**:

```python
import alkahest as ak

pool = ak.ExprPool()
a = pool.symbol("a")
zero, one = pool.integer(0), pool.integer(1)
opaque = pool.func("mystery", [a])           # no eval rule → vanishing undecidable

try:
    ak.Matrix([[opaque, zero], [zero, zero]]).nullspace()
except ak.LinearAlgebraError as e:
    print(e.code)          # E-LINALG-010
    print(e.remediation)   # substitute concrete values for the parameters

try:
    ak.Matrix([[opaque, zero], [zero, one]]).inverse()
except ak.MatrixError as e:
    print(e.code)          # E-MAT-004
```

A symbolic inverse that *does* return now **states the hypothesis it rests on**
(since 3.11), through the same out-of-band channel `solve` and `matrix_exp` use:

```python
ak.Matrix([[a, b], [c, d]]).inverse()
ak.matrix_inverse_side_conditions()    # ['((a * d) + (b * c * -1)) ≠ 0']
```

`adj/det` is the inverse *for the parameter values where `ad − bc` does not vanish*,
and whether a given set of values is on that locus is a question about the parameters
that only the caller can settle. An **empty** list means the determinant is a non-zero
rational constant and the hypothesis was **discharged**, not skipped. It is reset by
each `inverse` call, so read it before the next one. `matrix_exp_side_conditions()`
is the same channel for the eigenvalue gaps `matrix_exp` divides by.

`rank()` on symbolic entries is the **generic** rank: `ak.Matrix([[a]]).rank()` is `1`
and `ak.matrix_rank_side_conditions()` is `['a ≠ 0']` — the non-constant pivots the
elimination divided by. The rank is exact where they hold and an upper bound everywhere.

Before 3.8, "could not prove `det ≠ 0`" was read as "`det = 0`", and `nullspace()`
returned a **confident wrong basis** for any 2×2 with a symbolic determinant. If you
have results computed with 3.7 that came from `nullspace` on symbolic entries, recheck
them: verify `M @ v == 0` numerically rather than trusting the dimension.

`LinearAlgebraError` and `EigenError` are subclasses of `MatrixError`, so
`except ak.MatrixError` catches all three; `eigenvects()` raises `EigenError` carrying
code `E-LINALG-010` (the code names what could not be decided, not the wrapper).

### `eigenvals()` — two traps

1. **Casus irreducibilis.** For a 3×3 with an irreducible cubic characteristic
   polynomial and three real roots, `eigenvals()` returns the Cardano form, in which one
   cube root has a **negative radicand**. That expression is correct under the *real*
   cube-root convention; Alkahest is consistent about it and refuses to evaluate it
   (`eval_expr` → `E-EVAL-009`, `interval_eval` → an unbounded ball). Hand the same
   expression to SymPy/NumPy and the **principal** branch is taken instead: you get a
   confident number that is not an eigenvalue. Never export a radical eigenvalue to
   another tool without evaluating it in Alkahest first; prefer exporting a verified
   numeric enclosure (`refine_root`, `interval_eval`).
2. **It is not idempotent in memory.** `eigenvals()` interns a fresh gensym per call, so
   calling it repeatedly on the *same* matrix grows the pool by ~1.9 KB each time. Cache
   the result.

Symbolic eigenvalues are closed-form for 2×2 and, since 3.8.0, for parametric 3×3
matrices whose characteristic polynomial is an irreducible cubic (Cardano /
trigonometric path).

Note that products are built structurally, so entries come back unsimplified
(`((x * x) + (1 * 0))`). Call `.simplify()` on the result matrix, or `simplify`
on individual entries, before comparing or printing.

---

## ODE / DAE modeling

```python
import alkahest as ak
from alkahest import ODE, DAE, lower_to_first_order, pantelides

pool = ak.ExprPool()
t = pool.symbol("t")
y = pool.symbol("y")
k = pool.symbol("k")

ode = ODE.new([y], [pool.integer(-1)*k*y], t)
ode.order
ode.is_autonomous()
ode.state_vars()
ode.rhs()

ode_with_ic = ode.with_ic(y, pool.integer(1))

# Second-order → first-order
ode_1st = lower_to_first_order(x, pool.integer(-1)*x, 2, t)

# DAE index reduction (Σ-method / Pantelides). derivatives may be shorter than
# variables: the trailing ones are algebraic (e.g. a Lagrange multiplier).
# dae = DAE.new(eqs, [x, y, u, w, lam], [dx, dy, du, dw], t)
# reduced = pantelides(dae)   # reduced.index == 3 for the Cartesian pendulum
# Refusals: DaeError E-DAE-003 (not square / singular structure), E-DAE-004
# (malformed DAE.new), E-DAE-005 (reduced Jacobian singular).
```

Numeric integration and closed-form `dsolve` live in `alkahest.experimental`
(see below).

---

## Integral transforms and `dsolve` (experimental)

These live in `alkahest.experimental`, **not** at top level. Import the submodule
explicitly — `alkahest.experimental` is not an attribute of the top-level module
until imported:

```python
from alkahest import experimental as ex

t = pool.symbol("t")
s = pool.symbol("s")

ex.laplace_transform(sin(t), t, s)                        # (1 + s^2)^-1
ex.inverse_laplace_transform(pool.integer(1) / (s**2 + pool.integer(1)), s, t)   # sin(t)

ex.fourier_transform(...), ex.inverse_fourier_transform(...)
ex.z_transform(...), ex.inverse_z_transform(...)

# ODEs
ex.dsolve(eq, x, y, [yp, ypp])    # closed-form solution of a *scalar* ODE
ex.dsolve_system(ode)             # closed-form solution of y' = A·y + f(t)
ex.ode_integrate_rk4(...)         # numeric, fixed step
ex.ode_integrate_rk45(...)        # numeric, adaptive → OdeTrajectory
```

`dsolve` accepts **symbolic** constant coefficients, so the damped oscillator
`y'' + 2·z·w·y' + w**2·y = 0` solves rather than being refused. The sign of the
characteristic discriminant is parameter dependent and therefore undecidable, so
the answer says which branch it took: `method` is
`"constant_coefficient_symbolic"` when distinct roots were *assumed*, and the
dict's `side_conditions` / `notes` name the repeated-root case that the returned
two-parameter family does not span. Pass an `Assumptions` context as the fifth
argument to settle it (`D ≠ 0` removes the condition; `−D > 0` switches the
output to the real `e^{a·x}(C1·cos + C2·sin)` form).

`dsolve_system(equations, functions=[y(t), ...], t=t)` (or `ODE.from_equations(...)`)
accepts linear first/higher-order systems written with `y(t)` and `diff(y(t), t)`
and adds `result["functions"] = {y(t): ..., y'(t): ...}`; a singular leading matrix
(DAE) refuses with `E-ODE-030`, a symbolic one reports `det != 0`. Real data give
real closed forms (`cos`/`sin`/`cosh`/`sinh`, via `to_real_form`); `real_form=False`
returns the raw complex-exponential form. `Matrix.eigenvals()` and `solve(...)` take
the same `real_form` flag.

`integrate` of undefined-function derivatives reverses the chain rule: `f' -> f`,
`f*f' -> f**2/2`, `f'/f -> log f`, `2*t*f'(t**2) -> f(t**2)`, `t*f'' -> t*f' - f`
(polynomial of degree < k times `f^(k)`); `integrate(f, t)` refuses. `limit` of an
expression with `f(t)` refuses (`E-LIMIT-007`) unless `continuous=[f(t)]` is passed,
and then substitutes only where the expression is jointly continuous.

`dsolve_system` takes an `alkahest.ODE` (`d(state_vars)/dt = rhs`) and returns a
dict with `y_of_t`, `constants`, `fundamental_matrix` (`e^{At}`), `method`,
`side_conditions` and `notes`. Coefficients may be symbolic — the two-compartment
PK model `x' = -ka·x`, `y' = ka·x - ke·y` solves, with `ka ≠ ke` reported as a
side condition because the returned expression divides by that difference. A
defective (non-diagonalizable) `A` is handled without any Jordan machinery. It
refuses (`OdeError`, `E-ODE-030`…`E-ODE-034`) for a nonlinear system, a
time-dependent coefficient, or a symbolic non-triangular 3×3, whose spectrum
needs Cardano radicals that do not verify.

Other experimental exports worth knowing: `asymptotic_expand`, `multilimit`,
`puiseux_series`, `series_solve`, `residue`, `heaviside`, `dirac_delta`, `Fps`,
`to_jax`.

Transform round-trips are supported but not total — inverse Laplace covers
repeated irreducible quadratic poles and sinh/cosh forms as of 3.8.0. Literal
negative Heaviside/Dirac shifts (`θ(t+a)`, `δ(t+a)` with `a > 0`) are **refused**
with `E-TRANSFORM-004` (`E-TRANSFORM-001` before 3.10) rather than silently
applying the wrong unilateral formula. That code is the one to branch on: it
means the unilateral hypothesis is *refuted*, so unlike the table-gap codes
there is nothing a wider table would ever find. Since 3.10 these arrive as
`TransformError` with `.code` and `.remediation` set, not as a bare
`ValueError`; the same release did the same for `dsolve`, `dsolve_system`,
`series_solve`, `asymptotic_expand` and `Fps`.

---

## Probability and information theory (experimental, since 3.11)

A `Distribution` is a **name plus symbolic parameters**, carrying its density, its
support and the constraints that make it a distribution at all. Every derived
quantity is checked against numerical quadrature of its own defining integral
before it is returned.

```python
import alkahest as ak
from alkahest import experimental as ex

pool = ak.ExprPool()
mu, sigma, t, x = (pool.symbol(n) for n in ("mu", "sigma", "t", "x"))

N = ex.Normal(mu, sigma)     # also LogNormal, Uniform, Exponential, Gamma, Beta,
                             # Bernoulli, Binomial, Poisson, NegativeBinomial — ten laws
N.kind                       # 'Normal'
N.params()                   # [mu, sigma]
N.support()                  # ('real', None)
N.constraints()              # [sigma > 0]   — NOT decided, published for you

# Everything is a METHOD ON THE LAW. There is no `cdf(dist, x)`.
N.mean(); N.variance(); N.moment(3)
N.pdf(x); N.cdf(x)                     # 1/2·(1 + erf((x−mu)/(sigma√2)))
N.entropy()                            # 1/2 + 1/2·log(2·pi·sigma²)
N.skewness(); N.excess_kurtosis()      # EXCESS kurtosis: 0 for a normal, not 3

# The characteristic function is COMPLEX-VALUED.
phi = N.characteristic_function(t)
ak.evaluate(phi, {mu: 0.0, sigma: 1.0, t: 1.0}, mode="complex")
# the real modes return value=None, status="unsupported" — they do not drop
# the imaginary part

# Expectations
ex.expectation(ak.exp(x), x, N)                    # exp(mu + sigma²/2)
S, K = pool.symbol("S"), pool.symbol("K")
ex.expectation(ak.max(S - K, pool.integer(0)), S, ex.LogNormal(mu, sigma))
# → Black–Scholes, e^{mu+sigma²/2}·Φ(d₁) − K·Φ(d₂)

# Combination rules and information theory — signatures:
#   ex.expectation_affine(expr, [(var, dist), ...])           linearity; no independence needed
#   ex.variance_affine_independent(expr, [(var, dist), ...])  needs it, says so in the name
#   ex.kl_divergence(p, q, base=None)          D(P||Q) — not a distance
#   ex.cross_entropy(p, q)                     H(P) + D(P||Q), checked against −E_P[log q]
#   ex.mutual_information_independent(p, q)    0, under an independence you assert
a, b_, X, Y = (pool.symbol(n) for n in ("a", "b", "X", "Y"))
ex.expectation_affine(a * X + b_ * Y, [(X, N), (Y, ex.Exponential(pool.integer(2)))])
ex.kl_divergence(ex.Normal(pool.integer(0), pool.integer(1)), N)
```

`expectation_affine` still refuses a product of two variates (`E-PROB-002`): a list
of marginals says nothing about dependence. **Declare the joint law instead**, as
mutually independent blocks — `(var, Distribution)` or `([vars], MultivariateNormal)`:

```python
X, Y, Z = (pool.symbol(n) for n in "XYZ")
mvn = ex.MultivariateNormal([m1, m2], [[s11, s12], [s12, s22]])   # symbolic OK; Sylvester-checked
mvn.conditional([1], [a]).mean()        # [m1 + s12*(a - m2)/s22]   (Schur complement)
mvn.linear_transform(A, b); mvn.marginal([0]); mvn.pdf([x1, x2]); mvn.quadratic_form_expectation(A)
ex.joint_expectation(X**2 * Y**2, [([X, Y], mvn)])   # Stein/Isserlis, exact
ex.covariance(X + Y, X - Y, [([X, Y], mvn)])         # s11 - s22
ex.joint_variance(X * Z, [([X, Y], mvn), (Z, ex.Exponential(lam))])  # blocks independent
ex.sum_independent([ex.Normal(m1, s1), ex.Normal(m2, s2)])  # Normal(m1+m2, sqrt(s1²+s2²))
ex.order_statistic(ex.Exponential(lam), n, "max").mean()    # (digamma(n+1) - digamma(1))/lam
ex.order_statistic(ex.Beta(2, 3), 5, k=2).mean()            # k-th smallest of 5; any closed-form-CDF continuous law
ex.order_statistic(ex.Normal(0, 1), 5, k=2).pdf(x)          # n!/((k-1)!(n-k)!) F^(k-1) (1-F)^(n-k) f (moments: E-PROB-003 where the integrator declines)
mvn.entropy(); mvn.kl_divergence(mvn2); mvn.mutual_information([0], [1])   # bivariate: -log(1 - rho^2)/2
ex.entropy_asymptotic(ex.Binomial(n, p))   # LABELLED large-n approximation 1/2 log(2 pi e n p q) - gamma1^2/12; entropy() refuses
ex.expectation(x**3 * ak.cos(2*x), x, ex.Normal(mu, sigma))  # x^k * cos/sin under Normal: closed (Hermite at the complex tilted mean)
ex.Binomial(n, p).variance()            # symbolic n: n*p*(1-p); n integer on prob_side_conditions()
ex.NegativeBinomial(r, p)               # failures before r-th success (scipy nbinom)
ex.expectation(ak.log(x), x, ex.Gamma(k, theta))     # digamma(k) + log(theta)
```

`E[f(X)]` for `f` built from `x**s`, `log x`, `exp(a*x)`, `cos/sin(w*x)` under
Normal/Gamma/Exponential/Beta/LogNormal comes from a closed-form table (still gated
by quadrature); a decidably violated hypothesis (`E[1/X]`, `Gamma(1, θ)`) is
`E-PROB-006`, an undecidable one (`k - 1 > 0`) goes on `prob_side_conditions()`.
A factor coupling two *independent* blocks non-separably (`sin(X + Y)`) is `E-PROB-002`.

### The six `E-PROB-*` codes are four different instructions

| Code | Reading | Next step |
|---|---|---|
| `E-PROB-001` | A parameter that is a **number** is outside the law's constraint | Fix it. A *symbolic* parameter is never reported here — it goes on `constraints()` |
| `E-PROB-002` | Outside the modelled class (joint law, PGF for a non-lattice variate, cross-family KL) | Restate the query |
| `E-PROB-003` | The reduction integral was built and **this integrator** declined it | The message names the integral — go numeric |
| `E-PROB-004` | No closed form inside this library's primitives: `Gamma` CDF at non-integer shape, `Beta` CDF, the normal quantile (`erf⁻¹`), the log-normal characteristic function | Integer shape parameter, or numeric |
| `E-PROB-005` | A closed form **was computed and withheld** — quadrature of its own defining integral did not confirm it | Record `unknown`. Never downgrade to a warning |
| `E-PROB-006` | The quantity **does not exist** | **A verdict.** Stop looking |

### Generating functions report their convergence strip

```python
lam = pool.symbol("lam")
ex.Exponential(lam).moment_generating_function(t)   # lam/(lam − t)
ex.prob_side_conditions()                           # ['lam - t > 0', 'lam > 0']
```

`M_X(t) = lambda/(lambda − t)` holds **only** on `t < lambda`; outside the strip the
expression is still finite, still plausible and still wrong. A decidable argument
outside it raises `E-PROB-006`; an undecidable one publishes the condition on
`prob_side_conditions()`. **A law whose MGF is entire leaves that list empty, so
empty means _checked_, not _unexamined_.**

A `LogNormal` has no MGF at all — `E[e^{tX}]` is `+inf` for every `t > 0` — so
`moment_generating_function` and `cumulant` raise `E-PROB-006` there, while
`skewness` and `excess_kurtosis`, which are built from *central* moments, are
returned as usual. `probability_generating_function` is defined only on the
non-negative integers; asking a `Normal` raises `E-PROB-002` rather than handing
back the formal `E[exp(X·log z)]`, which is the *moment* generating function at
`log z` and says nothing about any `P(X = k)`.

### Differential entropy is not Shannon entropy

`Distribution.entropy()` is `H = −Σ p log p` on a discrete support and
**differential** `h = −∫ f log f` on a continuous one. They are not unified behind
one formula, and `h` is **not** the limit of `H`: it can be negative
(`Uniform(0, 1/2).entropy()` is `log(1/2)`, returned rather than clamped) and it is
**not invariant under a change of variables** — it shifts by `E[log|dx/dy|]`, which
is exactly the `mu` by which a `LogNormal`'s entropy exceeds the underlying
`Normal`'s. `base=None` is nats; `base=2` is bits.

`kl_divergence` is `+inf` whenever `P` charges a set `Q` gives probability zero, and
that case is **gated**, because the closed form does not fail there: substituting
`Uniform(0,1)` against `Uniform(0,1/2)` into `log((b₂−a₂)/(b₁−a₁))` returns `−0.693`,
a finite *negative* KL divergence, which Gibbs' inequality forbids. Decidably
non-nested supports raise `E-PROB-006`; an undecidable containment is published on
`prob_side_conditions()`. `P` and `Q` must be the same family.

---

## Vector calculus and quaternions (experimental, since 3.11)

```python
x, y, z = (pool.symbol(n) for n in ("x", "y", "z"))
rho, r, theta, phi = (pool.symbol(n) for n in ("rho", "r", "theta", "phi"))

cart = ex.Coordinates.cartesian(x, y, z)          # scale factors (1, 1, 1)
cyl  = ex.Coordinates.cylindrical(rho, phi, z)    # (1, rho, 1)
sph  = ex.Coordinates.spherical(r, theta, phi)    # (1, r, r·sin θ)
sph.vars(); sph.scale_factors(); sph.label

f = x * y + z                      # a scalar field
F = [x, y, z]                      # a vector field: three physical components
G = [z, x, y]

ex.gradient(f, cart); ex.divergence(F, cart); ex.curl(F, cart)
ex.laplacian(f, cart); ex.vector_laplacian(F, cart)
ex.dot(F, G); ex.cross(F, G); ex.norm(F)
```

Three things an agent must not get wrong:

1. **Fields are *physical* components** — the local orthonormal frame, the
   convention `sympy.vector` uses and the one an engineer means by "the ρ
   component". Not contravariant components, not `∂/∂ρ` basis coefficients.
2. **`vector_laplacian` is `∇(∇·F) − ∇×(∇×F)`**, which equals the componentwise
   scalar Laplacian **in Cartesian coordinates only**. Applying `laplacian` to each
   physical component of a cylindrical or spherical field silently drops the terms
   from the basis turning — `∇²(φ̂)` is `−φ̂/ρ²`, not `0`. This trap has no error
   code because there *is* a right answer; use the entry point.
3. **There is no constructor taking scale factors.** `Coordinates.from_embedding`
   derives them from a Cartesian parametrisation and **refuses** (`E-VEC-004`) a
   chart it cannot *prove* orthogonal, because every formula in the module assumes
   orthogonality and on a skew chart they still evaluate — to an expression that
   looks like a divergence and is not one. `E-VEC-005` is a degenerate scale factor.

```python
i = ex.Quaternion(pool.integer(0), pool.integer(1), pool.integer(0), pool.integer(0))
j = ex.Quaternion(pool.integer(0), pool.integer(0), pool.integer(1), pool.integer(0))
(i * j).components()      # (0, 0, 0,  1)  ==  k
(j * i).components()      # (0, 0, 0, -1)  == -k
```

`Quaternion(w, x, y, z)` takes four `Expr`s (no pool argument);
`Quaternion.identity(pool)` is the one constructor that takes the pool. `rotate(v)`
is the **active** rotation `v ↦ q v q⁻¹`, and `(q1 * q2)` applies `q2` first, so
`(q1 * q2).to_rotation_matrix() == q1.to_rotation_matrix() @ q2.to_rotation_matrix()`.

Two refusals worth planning for: `to_axis_angle()` raises `E-QUAT-002` for the
identity rotation, which has no axis because *every* unit vector is one; and
`from_rotation_matrix(m)` raises `E-QUAT-003` for anything it cannot check is a
proper rotation — `RᵀR = I` and `det R = +1` are verified and the recovered
quaternion must reproduce the matrix, and a **symbolic** matrix refuses outright,
because Shepperd's branch selection is a comparison between entries and there is
none to make on a symbol.

`VectorError` and `QuaternionError` are reached as `ex.VectorError` /
`ex.QuaternionError` — they are **not** on the top-level `alkahest` namespace,
unlike `ProbabilityError`, which is. All three subclass `ak.AlkahestError`.

---

## Units and dimensional analysis

```python
from alkahest import Quantity, Unit, dimension_of, convert_units
from alkahest import units as U
convert_units(Quantity(1, "inch"), "m").value      # Fraction(127, 5000) — exact, never float
(Quantity(2, "kg") * Quantity(3, "m/s^2")).unit == Unit("N")   # semantic equality
Quantity(1, "mg") + Quantity(1, "L")               # UnitError E-UNIT-001 (names both dimensions)
convert_units(Quantity(100, "degC"), "degF").value # 212; degC/degF only convert (E-UNIT-003 otherwise)
dimension_of(C, {D: "mg", V: "L", ka: "1/h", ke: "1/h", t: "h", F: "1"})  # Unit('mg/L')
U.integrate(Quantity(C, "mg/L"), Quantity(t, "h"), 0, Quantity(oo, "h")).unit  # mg*h/L
U.sin(Quantity(90, "deg"))                          # deg converted to rad first
```

- Unit strings: `"mg*h/L"`, `"kg m s^-2"`, `"m^(1/2)"`, SI prefixes (`µ`/`u`), `"m2"` is refused.
- `dimension_of` needs a unit for every symbol (`E-UNIT-005`); sums need equal *units*, not only
  dimensions (`E-UNIT-006`: `t_h + t_min`); transcendental arguments must be pure numbers (`E-UNIT-004`).
- Integration bounds for a dimensional variable must be `Quantity`s (or `0`/`±oo`).
- `U.unify_units(expr, units, prefer="finest")` converts a mixed-unit sum (`t_h + t_min` → `60*t_h + t_min`
  in min) instead of refusing it; returns a `Quantity` (rewritten formula, unit). `dimension_of` still refuses.
- `dimension_of` handles `Derivative(f(t), t)` nodes (`unit(f)/unit(t)`) when `f(t)` has a unit.
- `simplify_units(q)` renames exact matches to derived units (`kg*m/s^2 → N`); `derived=False` opts out.
- dB/Np/pH are not units: `U.db_to_ratio`, `ratio_to_db`, `np_to_ratio`, `ratio_to_np`,
  `ph_to_concentration`, `concentration_to_ph` convert explicitly (exact for powers of ten).

## Tensor calculus (metric → curvature, abstract indices)

```python
m = ak.Metric(g, [t, r, th, ph])        # g: n x n symmetric list (or Matrix); entries may use a(t)
m.christoffel()[a][b][c]                # Γ^a_bc (nested list); christoffel_first_kind() = Γ_abc
m.riemann(); m.riemann_lower()          # Tensor R^a_bcd ("uddd") / R_abcd ("dddd")
m.ricci(); m.ricci_scalar(); m.einstein(); m.weyl(); m.kretschmann()
m.is_ricci_flat()                       # exact proof (Kerr: True in < 1 s)
m.geodesic_equations([td, rd, thd, phd])   # accelerations -Γ^a_bc v^b v^c
m.simplify(e); m.is_zero(e); m.diff(e, r)  # the exact field (sin²=1-cos², rationalised dens)
a, b = ak.tensor_indices("a b")
G = m.ricci()[-a, -b] - m.as_tensor()[-a, -b] * m.ricci()[a, -a] / 2   # == m.einstein()
```

- Components are canonical: an identically-zero component is the literal `0`, never sampled.
- `T[0, 1]` is a component, `T[-a, b]` an `IndexedTensor`; `-a` = lower, `+a`/`a` = upper; a slot in the
  other variance is raised/lowered with the metric; repeated index (up+down) is summed.
- `symmetrize(a, b)`, `antisymmetrize(b, c, d)`, `.is_zero()`, `.components`.
- Refusals `TensorError E-TENSOR-*`: 001 shape, 002 not symmetric, 003 degenerate, 004 float entry,
  005 Piecewise, 008 Weyl for n < 3, 009 index misuse. `m.timings()` gives per-stage seconds.

## Controls: transfer functions, state space, Lyapunov / Riccati

```python
from alkahest import TransferFunction, StateSpace, lyapunov, care, lqr, kronecker, bode, margins
from alkahest import controls_side_conditions
G = TransferFunction(1, m*s**2 + b*s + k, s)      # num, den kept as given (no silent cancellation)
G.poles(); G.zeros(); G.dc_gain()                  # exact (radicals / RootOf), with multiplicity
G.to_ss()                                          # controllable canonical form == scipy tf2ss; 'm ≠ 0'
StateSpace(A, B, C, D).to_tf(s)                    # C(sI-A)^-1 B + D over det(sI-A); MIMO -> rows of TFs
(C_pid * G).feedback(); G.minreal()                # minreal states the cancelled factor
G.step_response(t); G.impulse_response(t)          # inverse Laplace; degree>2 factors -> exact sum over RootOf
G.discretize(T, "tustin"); sys.discretize(T, "zoh")# ZOH exact via matrix_exp of [[A,B],[0,0]]T
sys.controllability_rank(); controls_side_conditions()   # generic rank + pivot hypotheses
lyapunov(A, Q)            # A X + X A^T + Q = 0 (python-control lyap); exact for rational A of any size
dlyap(A, Q)               # Stein: A X A^T - X + Q = 0, exact (Cayley transform); dare(A,B,Q,R)/dlqr numeric
K, X = lqr(A, B, Q, [[r]])  # exact n<=2: stabilising branch's Hurwitz conditions stated; rational n>2 exact when
                            # the Hamiltonian's charpoly factors by half-plane (else numeric + stated fallback)
sys.minreal()             # MIMO: exact Kalman decomposition, transfer matrix verified unchanged
G.d2c("tustin"); margins(Gz)   # discrete: unit-circle margins, exact Tustin / nilpotent-ZOH inverse
bode(G, w); margins(G)    # numeric; margins = (gm, pm, w_phase_crossover, w_gain_crossover) like control.margin
```

- Exact unless an entry is a float (`method="numeric"` returns numpy arrays). Numeric routines need
  numeric data (`E-CTRL-003`: `G.subs({K: 2})` first) and numpy (`E-CTRL-006`).
- `E-CTRL-004` = the object does not exist (singular Lyapunov operator `λᵢ+λⱼ=0`, no stabilising
  ARE solution, infinite DC gain); `E-CTRL-005` = beyond the exact engine (use numeric).

## Bessel, Airy, zeta, polylog

```python
ak.bessel_j(Fraction(1, 2), x)      # sqrt(2)*pi^(-1/2)*x^(-1/2)*sin(x)  (half-integer → elementary)
ak.bessel_j(nu, x)                  # node; also bessel_y/i/k; bessel_j(0, x) is bessel_j0(x)
ak.spherical_jn(2, x)               # elementary for integer n; spherical_yn likewise
ak.airy_ai(x), ak.airy_bi_prime(x)  # Ai'' = x*Ai; exact at 0
ak.zeta(p.integer(4))               # pi^4/90; zeta(-1) = -1/12; zeta(3) stays; zeta(1) → E-SPECFN-006
ak.hurwitz_zeta(s, a), ak.polylog(s, z)   # polylog(2, z) is dilog(z); Li_{-n} rational
ak.zeta_prime(s)                    # diff(zeta(s), s); exact at 0, -1, 2, -2n; numeric via Arb
ak.zeta_deriv(3, s)                 # zeta^(3)(s); diff(zeta_prime(s), s) = zeta_deriv(2, s); numeric via Arb
ak.hankel1(Fraction(1, 2), x)       # J + iY, complex; half-integer → exp(I*x) form; hankel2 = J - iY
ak.expand_special(ak.subs(e, {nu: Fraction(1, 2)}))   # expand after subs
ak.evaluate(ak.bessel_j(nu, x), {nu: 2+0j, x: 1+1j})   # complex values via Arb
```

- `diff` in the order / `s` refuses (`E-DIFF-001`); `diff(zeta(s), s)` is `zeta_prime(s)`, the next ones `zeta_deriv(n, s)`; in `x` uses DLMF identities.
- `bound_on_box` / validated routines accept integer-order `bessel_j/y/i/k`, the Airy four, `zeta`, `polylog` (literal `s`, `|z|<1`), `polygamma` (literal order) and orthopoly with integer degree; symbolic/non-integer order → `E-VALIDATED-005`/`-001`.
- `Σ 1/k³` sums to `zeta(3)`; `∫x·J0 = x·J1`, `∫J1 = −J0`.
- f64/ball/complex values from Arb; non-real values (Y, K at x<0; Li_s(x>1)) decline in real mode.

## Γ/ψ values, Laurent series at poles, polygamma, hypergeometric pFq

```python
ak.euler_gamma(p), ak.catalan(p)    # exact symbols EulerGamma, Catalan (never floats)
ak.stieltjes_constant(p, 1)         # StieltjesGamma1; series(zeta(s), s, 1, n) is a Laurent series in these
ak.simplify(ak.digamma(p.integer(3)))       # 3/2 - EulerGamma; trigamma(1) = pi^2/6
ak.polygamma(2, p.integer(1))               # -2*zeta(3); polygamma(0, x) is digamma(x)
ak.series(ak.gamma(eps), eps, p.integer(0), 2)   # 1/eps - EulerGamma + (...)*eps + O(eps^2)
ak.series(m**(-2*eps)*ak.gamma(eps), eps, p.integer(0), 1)   # dim-reg: 1/eps - EulerGamma - 2 log m
ak.hyper([a, b], [c], z)            # node hyper(2, 1, a, b, c, z); diff in z shifts params
ak.expand_hyper(ak.hyper([1, 1], [2], z))   # -log(1 - z)/z; terminating → polynomial; Gauss at z=1
```

- `polygamma(1/2, x)` → `E-SPECFN-008`; pole literal → `E-SPECFN-006`; `hyper(..., [-2], z)` → `E-SPECFN-006`.
- F26: `evaluate(hyper(...), {z: 3+2j}, mode="complex")` — 2F1 continued past |z|=1 (cut [1,∞): limit from below, as mpmath); 3F2… with |z|≥1 declines. `hyper_transform(F, kind)`, kind ∈ `euler`, `pfaff`, `pfaff_b`, `1-z`, `1/z`, `1/(1-z)`, `1-1/z`, `quadratic`, `kummer` — exact RHS valid on a stated z-region; integer `a−b`/`c−a−b` (log case), literal z outside region, no quadratic family → `E-SPECFN-009`. `digamma(p/q)` exact for q ≤ 100 (Gauss); `polygamma(n, p/q)` exact for any rational (classical or `hurwitz_zeta(n+1, f)`).
- `ak.loggamma(x)`: log Γ, principal branch (≠ `log(gamma(x))` for x<0); `diff` → `digamma`; exact at integers ≤ 100.
- `ak.gammasimp(e)`: `Γ(x+n)/Γ(x)` → rising factorial, `Γ(x)Γ(1−x)` → `π/sin(πx)`, `Γ(x)Γ(x+½)` → `2^(1−2x)√π Γ(2x)`, `beta` → Γ ratio; `is_zero` uses it.
- `experimental.asymptotic_expand(f, x, n)` at +∞: Stirling (`loggamma`, `gamma`, `factorial`, `binomial`), `digamma`/`polygamma`, Bessel J/Y/I/K (rational order), `erfc`, `Ei`, `uppergamma`, Airy; argument `a*x+b`, `a>0`; exact coefficients, ball-gated.
- `series` handles Γ/ψ/ψ⁽ⁿ⁾ at `0, −1, −2, …` (residue of Γ at −k is (−1)^k/k!).

## Beta, incomplete gamma; Beta-family / Feynman-parameter definite integrals

```python
ak.beta(a, b); ak.uppergamma(s, z); ak.lowergamma(s, z)   # SymPy names/orders; Arb values
ak.uppergamma(p.rational(1, 2), z)  # sqrt(pi)*erfc(sqrt(z)); integer s → elementary
ak.integrate(x**a*(1-x)**b, x, p.integer(0), p.integer(1))  # Γ(a+1)Γ(b+1)/Γ(a+b+2), states a+1>0, b+1>0
ak.integrate(x**(s-1)*ak.exp(-x), x, c, p.pos_infinity())  # uppergamma(s, c) (c > 0 established)
ak.integrate(ak.log(m**2 - x*(1-x)*k**2), x, p.integer(0), p.integer(1))  # Piecewise on κ = m²/k² − 1/4
```

- Also `∫₀^∞ x^p/(c+dx)^r`, `∫₀^{π/2} sin^p cos^q`, `∫ x^p e^{−r x²}` (erfc tails), `∫₀¹ Q^{−n}` (states κ > 0).
- Rates/slopes/`Q(ends) > 0` must be established; unknown convergence → side condition; known divergence → E-INT-001.

## Orthogonal polynomials, Y_lm, 3j/6j/Clebsch–Gordan

```python
ak.legendre_p(3, x)                 # 5/2*x^3 - 3/2*x  (integer n → exact polynomial)
ak.assoc_legendre_p(2, 1, x)        # Condon–Shortley phase: -3x*(1-x^2)^(1/2)
ak.assoc_laguerre_l(n-l-1, 2*l+1, 2*r/n)   # hydrogen radial; alpha may be symbolic
ak.legendre_p(nsym, x)              # symbolic n → node: diff in x, f64/ball eval, P_n(1)=1
ak.expand_orthopoly(ak.subs(e, {nsym: pool.integer(5)}))   # expand once n is an integer
ak.spherical_harmonic_y(2, 1, theta, phi)  # explicit, SymPy's Ynm convention, uses I
ak.real_spherical_harmonic_y(1, 1, theta, phi)   # real tesseral basis (Wikipedia): sqrt(3/4pi)*sin(t)*cos(f); m<0 → sin(|m|f)
ak.wigner_3j(1, 1, 0, 0, 0, 0)      # -1/3*3^(1/2), exact (Racah)
ak.clebsch_gordan(F(1,2), F(1,2), 1, F(1,2), F(-1,2), 0)  # SymPy order (j1,j2,J,m1,m2,M)
ak.wigner_6j(1, 1, 1, 1, 1, 1)      # 1/6
```

- Families: `legendre_p`, `assoc_legendre_p`, `hermite_h` (physicists'), `hermite_he`
  (probabilists'), `laguerre_l`, `assoc_laguerre_l`, `chebyshev_t/u`, `gegenbauer_c`, `jacobi_p`;
  `expand=False` keeps the node. Expansion cap: degree 1000 (64 with a symbolic parameter) → `E-SPECFN-004`.
- `diff` in the degree/parameters refuses (`E-DIFF-001`); in `x` uses DLMF 18.9 identities.
- Selection rules give exact `0`; non-(half-)integer j → `E-SPECFN-001`, negative j → `E-SPECFN-002`.

## Noncommutative algebra

```python
X, P = (p.symbol(n, commutative=False) for n in ("X", "P")); I = p.imaginary_unit()
rule = ak.make_rule(X*P, P*X + I*hbar)            # matches inside X*P*P (contiguous run)
ak.simplify_with(X*P*P - P*P*X, [rule]).value      # 2*I*hbar*P (re-expands to a fixpoint)
ak.nc_rewrite(expr, [rule])                        # strict normal form; E-NC-001 if rules loop
ak.commutator(X, P**2, [rule]); ak.nc_expand((sx + sy)**2)   # order-preserving expansion
ak.simplify_pauli(sx*sy*sx).value                  # -sy  (nc symbols named sx, sy, sz)
ak.normal_order(a*ad**3, bosons=(a, ad))           # ad^3*a + 3*ad^2 ; fermions=(c, cd) too
ak.vacuum_expectation(a*a*ad*ad, bosons=(a, ad))   # 2
ak.gamma_trace([p_, q_, k_, l_])                   # in dot(p,q); [5, p,q,k,l] -> -4*I*levi_civita(p,q,k,l)
```

- Commutative `make_rule(A*B, C)` now rewrites `A*B*D` to `C*D` (sub-multiset match).
- Noncommutative symbols are never wildcards, even with lowercase names.
- `gamma_trace`: slots `0..3`, `5`, or a commutative symbol (slashed vector); metric (+,−,−,−);
  `levi_civita` has `ε^{0123} = +1`; ≤ 14 slots (`E-NC-006`).
- d dimensions (`tr 1 = 4`, γ⁵ and explicit components refused, `E-NC-005`):
  `ak.gamma_trace([mu, nu, mu, nu], dim=d, indices=[mu, nu])` → `4d(2−d)`;
  `ak.lorentz_contract(t1*t2, [m, n], d)` contracts a product of traces;
  `ak.gamma_contract([mu, nu, mu], [mu], d)` → `[((2−d), [nu])]`.
- Lie algebras: `su2 = ak.lie_su2(pool)`; `su2.commutator(J[0], J[1])` → `I*J3` (`[J_a,J_b] = i ε_abc J_c`);
  `ak.lie_su3(pool)` (Gell-Mann `f_abc`, `T = λ/2`; `ak.su3_f`, `ak.su3_d`); general
  `ak.lie_algebra(gens, {(1,2,3): f123, ...})` (1-based, Jacobi-checked, `E-NC-008`);
  methods `commutator`, `anticommutator`, `normal_order`, `casimir(inverse_metric=None)`, `rules`.
- Sequence wildcards: `ak.make_rule(A*X*B, C*X*C, sequence=[X])` — `X` (a noncommutative symbol)
  matches any contiguous run, possibly empty; leftmost start, shortest run; fires only inside a
  product of ≥ 2 factors; use with `simplify_with` (not `nc_rewrite`); `E-NC-009` for bad patterns.

## Sensitivity and adjoint systems

```python
from alkahest import sensitivity_system, adjoint_system, SensitivitySystem

ss = sensitivity_system(ode, [k])   # SensitivitySystem
ss.original_dim
ss.n_params
ss.extended_ode    # augmented ODE with sensitivity variables

adj = adjoint_system(ode, obj_grad_exprs)  # ODE run backward
```

---

## Context manager (thread-local defaults)

```python
import alkahest as ak

pool = ak.ExprPool()
with ak.context(pool=pool, domain="real", simplify=True):
    x = ak.symbol("x")   # pool and domain inferred
    y = ak.symbol("y")
    d = ak.diff(x**2 + x**2, x)  # .value is algebraically simplified

# simplify=True applies the general :func:`simplify` rewriter to results of
# diff / integrate / sum_* / product_* only — not to solve or simplify_trig.

# Inspect active context
ak.active_pool()
ak.active_domain()
ak.simplify_enabled()
ak.get_context_value("any_key")
```

---

## Budgets, cancellation, and determinism

Use these whenever you write a loop that calls Alkahest many times. A `Budget` is an
immutable `(wall_ms, max_steps, seed, max_bytes)` tuple pushed by `context(budget=…)`.

`max_bytes` is the memory analogue of `wall_ms`, and it is the one you cannot skip in an
unattended loop: without it, an exact-rational computation that outgrows the machine is
**not catchable at all** — GMP prints `GNU MP: Cannot allocate memory` and calls
`abort()`, so the whole interpreter dies and every result it was holding is lost, not
just the offending call. Alkahest additionally refuses (`E-BUDGET-005`) when the process
is about to exhaust a finite `RLIMIT_AS` (`ulimit -v`, a container limit), with or
without a budget.

```python
import alkahest as ak

with ak.context(pool=pool, budget=ak.Budget(wall_ms=300, max_steps=50_000, seed=7)):
    try:
        r = ak.integrate(hard_expr, x)
    except ak.BudgetExceededError as e:
        e.code      # E-BUDGET-001 wall clock | -002 max_steps | -003 cancelled
                    #             -004 max_bytes | -005 process address-space limit
        # deprioritise this candidate; DO NOT record it as "no antiderivative"

ak.request_cancel()      # process-wide flag, e.g. from a watchdog thread
ak.is_cancelled()        # read it
ak.clear_cancel()        # always clear it in a finally:
ak.budget_seed()         # the active budget's seed, for reproducible sampling
ak.active_budget(), ak.is_budget_active()
```

**There is no default budget**: with no `context(budget=…)` every call is unbounded, and
some legitimate ones take minutes. In an unattended loop, always set one.

What honours a budget (raising `BudgetExceededError`, never a partial result):
`integrate`, `limit`, `GroebnerBasis.compute`/`compute_f5`/`compute_raw` (incl.
`params=`), `solve` (Gröbner, back-substitution, `numeric=True`, `method="homotopy"`),
`solve_numerical`, `primary_decomposition`, `radical`, `triangularize`,
`rosenfeld_groebner`, `zeilberger`, `guess_holonomic`, `decide`, `sos_decompose` /
`prove_nonneg`, `factorint`. **`simplify`** has no error channel — it stops early and
returns the best value so far, silently. A single FLINT call (`factor_z` on one huge
polynomial) is not interruptible; the budget fires right after it.

The heavy entry points **release the GIL** around their core call, so
`request_cancel()` from another thread reaches one that is already running, including a
Gröbner basis or homotopy continuation.

Three limits to state plainly, because they change what you should write:

1. **`wall_ms` is cooperative.** The call stops at the first checkpoint *after* the
   deadline. Typical overshoot is a small additive term (a `wall_ms=300` budget trips at
   ~320 ms), but the granularity is one primitive polynomial operation, and on a
   high-degree integrand that operation is a **FLINT** call which nothing can interrupt —
   there a 300 ms budget can return after ~2 s.
2. **`run_with_wall_fallback` does not bound wall time for an uncooperative callee.** It
   joins its worker before raising, so it returns when the callee returns.
   `ak.run_with_wall_fallback(time.sleep, 3.0, budget=ak.Budget(wall_ms=50))` raises
   `E-BUDGET-001` after **3000 ms**. Use it to turn `simplify`'s silent truncation into a
   coded error, not to contain an unknown callee. The only hard bound is an **OS-level
   timeout** (subprocess / process watchdog).
3. **Budget frames are thread-local; the cancel flag is process-wide.** A
   `ThreadPoolExecutor` you create yourself runs unbudgeted unless you re-enter the budget
   inside the worker. `batch_map` does that for you.

## Batch fan-out (`batch_map`, `*_many`)

```python
from alkahest import batch_map, batch_map_iter, integrate_many, simplify_many, diff_many

outs = ak.integrate_many([x**2, ak.log(ak.log(x)), ak.sin(x)], x, parallel=True)
for item in outs:                 # BatchItem(index, ok, value, error, elapsed_ms)
    if item.ok:
        use(item.value)           # a DerivedResult
    elif item.error["code"].startswith("E-BUDGET-"):
        requeue(item.index)       # resource limit — undecided
    else:
        close(item.index, item.error)   # a verdict about the mathematics
```

- **A batch never raises for one bad element** and never drops a slot; the exception is
  captured into `item.error` with the failing exception's own `E-*` code
  (`E-BATCH-001` when it has none).
- `batch_map` returns in **input order** either way. `batch_map_iter` streams in input
  order when sequential, completion order when `parallel=True`.
- Under `parallel=True` the active budget is snapshotted and re-entered in each worker.
  `wall_ms` stays one sweep-wide deadline; `max_steps` becomes **per item**.
- One item tripping its budget never cancels its siblings. `request_cancel()` does cancel
  everything in the process — that is the point of it being process-wide.

## Optional PARI/GP interop: `alkahest.pari`

Pure Python, GPL boundary: needs a separately installed `cypari` or `cypari2`
(`pari.available()`); otherwise every call raises `E-PARI-001`. Results are exact
Alkahest objects and are re-verified in-process (`.verification`); a PARI answer that
fails a check raises `E-PARI-003`. Read the trust label before quoting a result.

```python
from alkahest import pari
d = pari.number_field_invariants([5, 0, 1], primes=[2, 3])   # or a NumberField (monic)
d.discriminant, d.class_number, d.class_group, d.fundamental_units, d.galois
d.certification        # 'certified' | 'grh_conditional' (class group/units/regulator)
e = pari.elliptic_curve_invariants([0, -1, 1, -10, -20], ap_bound=50)   # 11a1
e.conductor, e.ap, e.torsion, e.analytic_rank
e.l_value              # ArbBall of L(E,1) (rank 0) or L'(E,1) (rank 1)
e.mw_rank_status       # 'proven' | 'bounds_only'; mw_points independent, NOT saturated
m = pari.modular_forms(23, 2, nmax=20)   # S_k(Gamma0(N)); orbits carry NumberField eigenvalues
pari.ramanujan_tau(10)  # pure-Python oracle, no PARI
```

## Autoresearch modules: `ansatz`, `crosscheck`, `smt`

All three are `alkahest.<name>`; they resolve on attribute access, no separate import
needed.

```python
# --- alkahest.ansatz: guess a shape, let the CAS pin the constants ---
from alkahest.ansatz import polynomial, rational, exponential_polynomial, \
    linear_combination, quadratic_form, fit, enumerate_family, certify_nonneg

A = polynomial(pool, [x], degree=2)          # c_0 + c_1*x + c_2*x^2
sol = fit(A, A.expr - (x**2 - pool.integer(3)*x + pool.integer(2)))
sol.expr          # (2 + x^2 + (x * -3))
sol.status        # 'exactly_verified'
sol.rank, sol.free, sol.assignment, sol.residual, sol.certificate
# No member of the family fits -> AnsatzError E-ANSATZ-003.  That is a CLOSED BRANCH
# for this family, not a proof that no such object exists.

# --- alkahest.crosscheck: differential-test against another CAS (SymPy) ---
c = ak.crosscheck.check("integrate", x**2, x)
c.outcome        # 'agree' | 'diverge' | 'incomparable' | 'unavailable'
report = ak.crosscheck.sweep(cases=50, seed=7)   # seeded, reproducible
report.summary()
ak.crosscheck.oracles()          # which oracles are installed
ak.crosscheck.to_sympy(expr)     # one-way translation
# 'unavailable' = no oracle installed. It is NEVER reported as agreement.
# SWEEP_OPERATIONS is ('diff', 'integrate', 'simplify') — narrower than OPERATIONS.

# --- alkahest.smt: hand a discrete / mixed int-real subproblem to z3 or cvc5 ---
n = pool.symbol("n", "integer")
f = ak.And(pool.gt(x, n), pool.lt(x * x, pool.integer(10)))
ak.smt.supported(f).recommendation    # 'smt' | 'prefer_in_tree' — ask BEFORE solving
print(ak.to_smtlib(f))                # SMT-LIB 2 text; works with no solver installed
res = ak.smt.solve(f, budget=ak.Budget(wall_ms=5000))
res.status        # 'sat' | 'unsat' | 'unknown'
res.model         # exact Fractions — substituted back and checked in-process
```

Trust rules for `smt`, which an agent must not blur:

- **`sat` is checked** (`verification["status"] == "exactly_verified"`): the model was
  substituted back and evaluated exactly. A model that fails raises `E-SMT-004`.
- **`unsat` is `externally_asserted`** — nothing in Alkahest verified it, and it is
  deliberately excluded from `research.MACHINE_CHECKED_STATUSES`. Report it as "z3 says
  unsat", not as proved.
- **Algebraic-number witnesses are refused** (`E-SMT-003`) rather than converted to
  floats. Do not work around this by evaluating the `root-obj` yourself.
- **Read `res.sorts` before `res.status`.** `status` says the answer was checked; `sorts`
  (`{'n': 'Int', 'x': 'Real'}`, mirrored into `res.verification`) says *which question*
  was answered. A symbol built without an integer domain is declared `Real`, which turns
  an integer feasibility question into its real relaxation — and that relaxation's model
  is a genuine model of the formula as emitted, so it back-substitutes cleanly and reports
  `sat` / `exactly_verified` all the same. No status field distinguishes the two.
  Set the domain per symbol (`pool.symbol("n", "integer")`) or ambiently
  (`with ak.context(pool=pool, domain=ak.Domain.Integer):` — since 3.8 `pool.symbol` picks
  that up too, so it agrees with `ak.symbol`).
- `smt.solve` takes **quantifier-free** formulas; `to_smtlib` exports quantified ones.
  If you wrote the question as `Exists(x, Exists(y, body))`, **pass `body`**: a sat query
  already asks whether some assignment satisfies the formula, so the free variables of
  `body` are implicitly existentially quantified and the model is the witness. The two ask
  `solve` the same question; the `E-SMT-002` refusal is only about the wrapper. This does
  not extend to `Forall` (or an `Exists` beneath one) — export it or use `decide`.

## Memory: `ExprPool` never reclaims

There is no `clear`, no refcount and no GC. **The only way to free interned nodes is to
drop the whole pool**, and every `Expr` / `Matrix` / `Series` / `DerivedResult` holds a
strong reference to its pool — so keeping one result keeps every node ever interned.

Growth on a shared pool is linear and unbounded (~200 bytes/node; ~2–3.5 KB per
`integrate` call) while per-call **latency stays flat**, so a long loop OOMs with no
slowdown to warn you. There is no `len()` on `ExprPool`, so you cannot watch it either.

Write loops like this:

```python
for problem in problems:
    pool = ak.ExprPool()                      # fresh pool per problem
    x = pool.symbol("x")
    with ak.context(pool=pool, budget=ak.Budget(wall_ms=500)):
        r = ak.integrate(build(pool, problem), x)
    record(r.to_dict(mode="compact"))         # a plain dict outlives the pool
    del pool, x, r                            # dropping the pool reclaims everything
```

Never carry a live `Expr` between iterations — `to_dict()` / `to_json()` / `str()` exist
partly for this. One operation grows even on identical input: `Matrix.eigenvals()`
(fresh gensym per call, ~1.9 KB); cache it. And the LLVM (`+jit` / `+full`) JIT leaks an
LLVM context per compile, so do not compile in a loop under those wheels.

---

## Error handling

All errors inherit `AlkahestError` and carry `.code`, `.remediation`, `.span`.

| Exception | Code prefix | Trigger |
|-----------|-------------|---------|
| `ConversionError` | `E-POLY-*` | Expression is not polynomial |
| `DomainError` | `E-DOMAIN-*`, `E-EVAL-*` | Side condition violated; `E-EVAL-009` = undefined at this point |
| `DiffError` | `E-DIFF-*` | Differentiation failed |
| `IntegrationError` | `E-INT-*` | No integration rule (`E-INT-001`); proven non-elementary (`E-INT-004`) |
| `LimitError` | `E-LIMIT-*` | Limit could not be established |
| `SeriesError` | `E-SERIES-*` | Series expansion failed |
| `MatrixError` | `E-MAT-*` | Shape mismatch, proven singular (`E-MAT-003`), **undecidable determinant (`E-MAT-004`)** |
| `LinearAlgebraError` | `E-LINALG-*` | *Subclass of `MatrixError`.* Elimination / decompositions; **undecidable entry (`E-LINALG-010`)** |
| `EigenError` | `E-EIGEN-*` | *Subclass of `MatrixError`.* Eigen/Jordan; defective matrix (`E-EIGEN-005`) |
| `CadError` | `E-CAD-*` | **`decide` refused** — outside the fragment, or an untestable irrational boundary point |
| `SosError` | `E-SOS-*` | No positivity certificate of this shape/degree (`E-SOS-002` — **a refusal: record `unknown`, not "not SOS"**); proved negative with a witness point (`E-SOS-003` — the only SOS verdict) |
| `HolonomicError` | `E-HOLO-*` | `zeilberger` outside the proper-hypergeometric class; `q_zeilberger` outside the `q`-hypergeometric one (`E-HOLO-020`) or with a non-rational shift quotient (`E-HOLO-024` — **permanent, not a bounds problem**); `telescope2d`/`telescope_md` outside the proper-hypergeometric-in-the-bound-indices class (`E-HOLO-040`), search exhausted — including a resource ceiling refusal, see item 31 — (`E-HOLO-041`), or a malformed call (`E-HOLO-042` — indices not pairwise distinct, or empty); `guess_holonomic` given too few terms to confirm a fit (`E-HOLO-005` — **a refusal: record `unknown`, not "no recurrence"**); `ModularRecurrence` / `binomial_mod` given an unsupported prime-power modulus (`E-HOLO-006`), a step with no `p`-adic integer answer (`E-HOLO-007` — **permanent**) or a working precision past `2**62` (`E-HOLO-008` — **resource: record `unknown`**) |
| `ValidatedError` | `E-VALIDATED-*` | Rigorous-bounds request unsupported / singular / malformed |
| `OdeError` | `E-ODE-*` | Every ODE engine, one class per prefix: construction (`001`–`003`), `dsolve` (`010`–`014`; `011` = a candidate that failed substitution verification and was **withheld**, `013` = class recognised but its quadrature did not close, `014` = Riccati with no particular solution to seed it), the numeric integrators (`020`–`026`), `dsolve_system` (`030`–`034`), `series_solve` (`040`–`045`; `041` = an irregular singular point, where **no** Frobenius series exists, `044` = a candidate series that failed the exact-residual gate). The `series_solve` block moved off `020`–`025` in 3.10, where it collided with the numeric one |
| `TransformError` | `E-TRANSFORM-*` | Laplace (`00x`), Fourier (`01x`), Z (`10x`) and their inverses. `001`/`011`/`101` and `002`/`102` are **table gaps** — a wider table would close them. `004` and `013` are **refuted hypotheses**: the unilateral transform sees `t ≥ 0` only (`L{θ(t+1)} = 1/s`, not `e^s/s`; an advance factor `e^{+as}` on the inverse is the transform of no causal function), and a non-positive Fourier decay rate makes the defining integral diverge. Record the second kind as **there is nothing to find**, not as "try again later". A *symbolic* parameter is neither — it is answered, with the hypothesis on the thread-local `experimental.transform_side_conditions()` (these functions return a bare `Expr`; there is no `.side_conditions` field to read) |
| `AsymptoticError` | `E-ASYMPT-*` | `asymptotic_expand`; `004` = an expansion the numeric `o()`-gate could not confirm, **withheld** rather than returned; `005` = a scale outside the implemented rules |
| `FpsError` | `E-FPS-*` | Formal power series — a pole at the origin (`001`/`002`), a non-rational coefficient (`003`), or a constant-term hypothesis (`004`–`006`: `f(0) = 0` for composition/`exp`/reversion, `= 1` for `log`, `≠ 0` for the inverse) |
| `DaeError` | `E-DAE-*` | DAE index reduction failed |
| `JitError` | `E-JIT-*` | JIT compilation failed |
| `SolverError` | `E-SOLVE-*` | Polynomial solver failed |
| `SumError` / `ProductError` | `E-SUM-*` / `E-PROD-*` | Summation / product failed |
| `PslqError` | `E-PSLQ-*` | Integer relation not justified by the input precision (`E-PSLQ-004`), or false for the exact rationals supplied (`E-PSLQ-005`) |
| `IoError` | `E-IO-*` | Pool checkpoint I/O |
| `PoolError` | `E-POOL-*` | Cross-pool or closed-pool misuse |
| `NumberTheoryError` | `E-NT-*` | Invalid input to number-theory helpers |
| `ParseError` | `E-PARSE-*` | String parse failures |
| `RsolveError` | `E-RSOLVE-*` | Recurrence / `rsolve` failures |
| `BudgetExceededError` | `E-BUDGET-*` | `001` wall clock, `002` `max_steps`, `003` cancelled |
| `AnsatzError` | `E-ANSATZ-*` | Family construction or fitting; `003` = no member fits |
| `CrossCheckError` | `E-XCHECK-*` | Check could not be posed; `002` = no oracle installed |
| `SmtError` | `E-SMT-*` | Export/solver/model-lift; `003` = algebraic witness, `004` = model failed the check |
| `CertificateUnavailableError` | `E-CERT-*` | A Lean certificate was required but withheld |
| `ProbabilityError` | `E-PROB-*` | The experimental distribution surface. `001` = a **numeric** parameter outside the law's constraint (a symbolic one goes on `constraints()` instead); `002` = outside the modelled class (joint law, PGF for a non-lattice variate, cross-family KL); `003` = the reduction integral was built and **this integrator** declined it, and the message names it; `004` = no closed form inside this library's primitives (`Gamma`/`Beta` CDF, the normal quantile, the log-normal characteristic function); `005` = a closed form **computed and withheld** because quadrature of its own defining integral did not confirm it — **record `unknown`**; `006` = the quantity **does not exist** (a divergent expectation, an MGF outside its convergence strip, an infinite KL divergence) — **a verdict, stop looking** |
| `VectorError` | `E-VEC-*` | Vector calculus over an orthogonal chart. `004` = a chart `from_embedding` could not **prove** orthogonal — undecided is a refusal, because the formulas still evaluate on a skew chart, to something that looks like a divergence and is not one; `005` = a degenerate scale factor. Reached as `experimental.VectorError`, not `alkahest.VectorError` |
| `UnitError` | `E-UNIT-*` | Units (`alkahest.units`). `001` = different dimensions in a sum/conversion (both named); `002` = bad unit string; `003` = `degC`/`degF` used in arithmetic (affine — convert to K); `004` = a function argument that is not a pure number; `005` = a symbol with no unit in `dimension_of`; `006` = same dimension, different units in a sum; `007` = irrational scale under a fractional power |
| `NcError` | `E-NC-*` | Noncommutative algebra. `001` = word rewriting did not reach a normal form within `max_steps` (non-terminating rules); `002` = expansion past the size caps; `003` = rule lhs not one word; `004` = bad ladder modes; `005` = bad γ slot; `006` = γ trace past 14 slots; `007` = vacuum expectation over a non-ladder factor; `008` = bad Lie-algebra table / failed Jacobi; `009` = bad sequence-wildcard pattern |
| `TensorError` | `E-TENSOR-*` | Tensor calculus (`alkahest.tensor`). `001` = shape / coordinates; `002` = metric not symmetric; `003` = determinant identically zero; `004` = float entry; `005` = Piecewise or other unrepresentable node; `006` = missing derivative; `007` = denominator vanishes identically; `008` = Weyl for n < 3; `009` = abstract-index misuse |
| `QuaternionError` | `E-QUAT-*` | `001` = a zero or undecided norm; `002` = the axis of the identity rotation, which **does not exist** — every unit vector is one, and the conventional `(0,0,1)` is a stated answer to a question with no answer; `003` = a matrix that could not be checked to be a proper rotation, including any symbolic matrix. Reached as `experimental.QuaternionError` |

```python
from alkahest import ConversionError, IntegrationError

try:
    poly_normal(sin(x), [x])
except ConversionError as e:
    print(e.code)          # "E-POLY-006" (non-polynomial function in input)
                           # "E-POLY-001" is a different case: unexpected symbol
    print(e.remediation)   # human-readable fix hint
```

### Refusal vs verdict — the distinction that matters most

Some codes are **refusals**: "I could not establish this, and the alternative to saying
so is a confident wrong answer." Others are **verdicts** about the mathematics. Never
report a refusal to the user as a negative result, and never record one as a closed
branch in a search.

| Refusals (⇒ *undecided*) | Verdicts (⇒ a real answer) |
|---|---|
| `E-CAD-001`, `E-LINALG-010`, `E-MAT-004`, `E-SOS-002`, `E-ANSATZ-003`, `E-SMT-003`, `E-INT-001`, `E-LIMIT-003/005`, `E-PROB-003`, `E-PROB-005`, `E-TRANSFORM-001/011/101/002/102`, `E-BUDGET-001..005` | `E-INT-004` (proven non-elementary), `E-MAT-003` (proven singular), `E-EVAL-009` (undefined at this point), `E-TRANSFORM-004/013` (a refuted hypothesis — there is nothing a wider table would find), `E-PROB-006` (the quantity does not exist), `E-QUAT-002` (the identity rotation has no axis), an `unsat` from `smt` (but only as *externally asserted*) |

When Alkahest refuses, say so precisely: *"Alkahest declined to decide this (E-CAD-001);
it is not a disproof."* Then offer an escalation route rather than substituting an
unverified answer from elsewhere.

---

## Available math functions

`sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2`, `sinh`, `cosh`, `tanh`,
`asinh`, `acosh`, `atanh`,
`exp`, `log`, `sqrt`, `erf`, `erfc`, `gamma`, `digamma`, `trigamma`,
`lambert_w`, `bessel_j0`, `bessel_j1`, `elliptic_e`, `elliptic_f`, `elliptic_k`, `elliptic_pi`,
`exp_integral_ei` (Ei), `log_integral` (li), `sin_integral` (Si), `cos_integral` (Ci),
`sinh_integral` (Shi), `cosh_integral` (Chi),
`fresnels`, `fresnelc` (normalised π/2 convention, `S(∞) = C(∞) = 1/2`),
`dilog` (`Li₂`, principal branch, cut on `[1, ∞)`; declines for `x > 1`),
`re`, `im`, `arg`, `conjugate`,
`abs`, `sign`, `floor`, `ceil`, `round`,
`min`, `max`, `piecewise`

All return `Expr`. They shadow Python builtins inside `alkahest` — use `alkahest.abs(expr)` to avoid ambiguity.

`atan2`, `gamma`, `min`, and `max` are reachable as attributes (`alkahest.gamma(...)`)
but are **not** in `__all__`, so `from alkahest import *` will not bring them into
scope — import them by name.

The exponential-integral family follows DLMF §6.2. `cos_integral`, `cosh_integral` and
`log_integral` are **complex** on the negative reals (`Ci(-x) = Ci(x) ± iπ`), and
`log_integral` is a Cauchy principal value for `x > 1` with a singularity at `x = 1`;
numeric evaluation refuses there rather than returning a real part. Each has a
derivative rule (`exp(x)/x`, `1/log x`, `sin(x)/x`, `cos(x)/x`, `sinh(x)/x`,
`cosh(x)/x`) and a validated-bounds Taylor rule. `parse()` accepts them as `Ei`, `li`,
`Si`, `Ci`, … .

For `piecewise`, branches are `(condition, value)` pairs (SymPy's `(value, condition)` is also
accepted) and conditions must be symbolic predicates from the pool (not Python `>`):

```python
cond = pool.gt(x, pool.integer(0))
pw = alkahest.piecewise([(cond, x)], pool.integer(-1) * x)
```

---

## Pytree utilities (JAX-style)

```python
from alkahest import flatten_exprs, unflatten_exprs, map_exprs, TreeDef

leaves, treedef = flatten_exprs({"x": x_expr, "y": [y1, y2]})
# Note the argument order: leaves FIRST, treedef second (JAX puts treedef first).
reconstructed = unflatten_exprs(leaves, treedef)
mapped = map_exprs(lambda e: diff(e, x).value, {"f": f_expr})
```

---

## Parsing and pretty-printing

```python
from alkahest import parse, latex, unicode_str, ParseError

e = parse("x^2 + 2*x + 1", pool, {"x": x})
latex(e)
unicode_str(e)
```

Reserved names in `parse` (when not bound in the `symbols` dict): `I` = imaginary unit, `E` = `exp(1)`, `oo`/`∞` = +∞, and `pi`, `EulerGamma`, `Catalan`, `Glaisher`, `GoldenRatio` are named real constants. Bind the name in `symbols` to use it as a variable. `3/4` between integer literals is the exact rational.

**Round-trip fidelity is a correctness property here** (since 3.11): every printed
form is required to re-read as the expression that was printed. A printer that
emits something re-parsing to different mathematics is a silent wrong answer with
extra steps — the caller copies the output, feeds it back, and nothing is raised
anywhere. What changed, in case you have pinned output from an older release:
`latex` collapses runs of an identical factor into a power (`x·x` → `x^2`, not the
juxtaposed `x x`), puts an explicit `\cdot` before a factor that begins with a digit
(`2 3^n` set as `23^n` in math mode), parenthesises a factor whose rendering starts
with `-` (`x -1.5` read as `x − 1.5`), renders a float in exponent notation as
`2.5 \times 10^{-1}` rather than copying `2.5e-1` into math mode, and prints logical
connectives at their own precedences; `unicode_str` no longer emits the spurious
`¹` on a base moved into the denominator.

---

## Summation, products, number theory

- Discrete summation: `sum_indefinite`, `sum_definite`, `verify_wz_pair` (True = proved, False = refuted, `SumError` E-SUM-001 = undecided); linear recurrences: `solve_linear_recurrence_homogeneous`, `rsolve`.
- Infinite sums: `sum_definite(term, k, lo, pool.pos_infinity())` (or `parse("oo")`) sums `P(k)·q^k` (geometric / arithmetico-geometric, any ratio free of `k`) and rational terms with linear poles (`Σ 1/(k²+k) = 1`, `Σ 1/k⁴ = π⁴/90`). `|q| < 1` comes back as a side condition (`s.steps[0]["side_conditions"]`, e.g. `'(1 + (-1 * abs(r))) > 0'`) unless the assumptions decide it — declare `Domain.Positive` symbols or use `with ak.context(assumptions=...)` stating `r > 0`, `r < 1`. Also: `Σ 1/(k²+a²)` (coth/tanh closed forms; `a² > 0` stated), `Σ rᵏ/k = −log(1−r)`, `Σ rᵏ/kˢ = polylog(s, r)`, and any hypergeometric term (`gamma`/`factorial`/`binomial` of integer-slope arguments, `q^k`) as `t₀·hyper(a, b, z)`, expanded when known (`Σ qᵏ/k! = exp(q)`, `Σ (−1)ᵏ/(2k+1) = π/4`). Divergent series raise `E-SUM-003`; non-elementary cases (`Σ 1/((k+1)(k²+1))`) raise `E-SUM-002`.
- Symbolic products: `Product`, `product_indefinite`, `product_definite`.
- Integer number theory (FLINT-backed): `alkahest.number_theory` (`isprime`, `factorint`, `discrete_log` — Pohlig–Hellman, cost follows the largest prime factor of the order; honours `ak.context(budget=...)`, …).

---

## Plotting

Alkahest never bundles a plotting library. All plot functions detect what is installed and call into it. The default backend is **Matplotlib**; **Plotly** is the interactive alternative (`backend="plotly"`).

```python
import alkahest as ak

pool = ak.ExprPool()
x = pool.symbol("x")
y = pool.symbol("y")

# 1-D curve — uses matplotlib by default, or plotly if specified
ax  = ak.plot(ak.sin(x), x, (-6.28, 6.28))
fig = ak.plot(ak.sin(x), x, (-6.28, 6.28), backend="plotly")

# 2-D surface
ak.plot3d(ak.sin(x) * ak.cos(y), x, y, (-5, 5), (-5, 5))

# Parametric curve
t = pool.symbol("t")
ak.plot_parametric(ak.cos(t), ak.sin(t), t, (0, 6.28318))

# Implicit curve f(x, y) = 0
ak.plot_implicit(x**2 + y**2 - pool.integer(1), x, y, (-2, 2), (-2, 2))

# Root markers on x-axis
p = ak.UniPoly.from_symbolic(x**3 - x, x)
ak.plot_roots(p, x)

# Series truncation vs exact
s = ak.series(ak.cos(x), x, pool.integer(0), 6)
ak.plot_series(s, ak.cos(x), x, (-4, 4))

# Expression DAG (graphviz package → rendered figure; else DOT string)
dot_or_src = ak.plot_dag(ak.sin(x**2))

# Dependency-free SVG — no matplotlib/plotly needed
svg_str = ak.plot_svg(ak.sin(x), x, (-6, 6))
# Use in Jupyter: from IPython.display import SVG; SVG(svg_str)
```

All `plot*` functions accept `**kw` forwarded to the backend. `plot` / `plot_parametric` also accept `ax=` (matplotlib) or `fig=` (plotly) to draw onto an existing figure.

GPU-accelerated plotting for dense grids (experimental; requires `pip install fastplotlib`):

```python
from alkahest.experimental._fastplotlib import fplot, fplot3d
fplot(ak.sin(x), x, (-10, 10), n=100_000)   # 100k-point GPU line
```

---

## Reinforcement learning

`alkahest.rl` exposes **verifiable RL environments** backed by the CAS. The core layer (`alkahest.rl.core`) is trainer-agnostic; domain environments live under `alkahest.rl.envs.*` and optionally integrate with [Prime Intellect Verifiers](https://github.com/PrimeIntellect-ai/verifiers).

```bash
pip install "alkahest[rl]"   # Python ≥ 3.10; adds verifiers + datasets
```

```python
from alkahest.rl.envs.integration import IntegrationVerifier, load_environment

verifier = IntegrationVerifier()
# reward = verifier.verify(model_output, {"f_expr": f, "is_elementary": True, "pool": pool})

env = load_environment(difficulty_tier=0, n_train=1000, n_eval=100, adaptive=True)
```

| Component | Description |
|-----------|-------------|
| `IntegrationVerifier` | Layered check: symbolic diff → e-graph → interval spot checks; rewards honest refusal on NonElementary integrands |
| `load_environment()` | Returns a `verifiers.SingleTurnEnv` with Risch-tier curriculum |
| `recipes/verl_integration_reward.py` | Drop-in reward for [veRL](https://github.com/volcengine/verl) |

**Environments Hub:** [`alkahest/alkahest-symbolic-integration`](https://app.primeintellect.ai/dashboard/environments/alkahest/alkahest-symbolic-integration) — install with `prime env install alkahest/alkahest-symbolic-integration`. Full checklist in the [RL guide](https://alkahest-cas.github.io/docs/guide/rl/).

---

## Stable vs experimental API

Alkahest follows semantic versioning from `1.0`. The stable surface is everything re-exported from `alkahest_cas::stable` (Rust) and `alkahest.__all__` (Python). Experimental APIs live under `alkahest_cas::experimental` and `alkahest.experimental` and may change in minor releases—prefer top-level exports for agent-written code unless the user asks for experimental features.

Symbolic complex constructors (`conjugate`, `re`, `im`, `arg`) are experimental.
Principal `arg` only folds domain-safe literals (`arg(Positive)`, `arg(I)`);
`arg(0)`, negative reals, and branch-cut expressions stay unevaluated.

Constructing `arg(...)` does **not** fold on its own — it builds an unevaluated node.
The domain-safe folds are `simplify` rewrite rules, so you must call `simplify`:

```python
ak.arg(I)                      # arg(I)          — unevaluated node
ak.simplify(ak.arg(I)).value   # (pi * 1/2)      — folded
```

---

## Primitive registry

The registry is **read-only introspection**. There is no public API for registering
custom primitives from Python — do not attempt `reg.register(...)`, it does not exist.

```python
from alkahest import PrimitiveRegistry

reg = PrimitiveRegistry.default_registry()
reg.is_registered("sin")        # bool
reg.capabilities("sin")         # which rules (diff, integrate, …) are implemented
reg.coverage_report()           # structured coverage across all primitives
reg.coverage_report_markdown()  # same, rendered as a Markdown table
```

---

## Key rules for agents

1. **Always create a pool first.** `ExprPool()` before any symbol or expression. Optional: `with ak.context(pool=pool): x = ak.symbol("x")` to avoid repeating `pool=`.
2. **Pool first; literals in arithmetic are OK.** Use `x + 1`, not only `x + pool.integer(1)`. Use `pool.rational(p, q)` for exact rationals; `subs` accepts Python `int`/`float` in the mapping.
3. **Read `.value` for the expression** — for the operations that return `DerivedResult`. `series` returns a `Series`, `solve` returns a list of dicts, and `evaluate` returns an `EvaluationResult`; none of those have `.value`. See the table in [Return type](#return-type-derivedresult).
4. **Use specific simplifiers.** Prefer `simplify_trig`, `simplify_log_exp`, `collect_like_terms` over the catch-all `simplify` when the structure is known — it is faster.
5. **Polynomial conversions raise.** `UniPoly.from_symbolic` and `poly_normal` raise `ConversionError` for non-polynomial input — catch it.
6. **`solve` / Gröbner-side APIs are available in all PyPI wheels.** The `groebner` Cargo feature is a default since 2.3.1 — no feature flag or `ImportError` guard needed. Default PyPI wheels also include egglog (`HAS_EGRAPH` is typically `True`); use `simplify_egraph` when rule-based simplification is insufficient.
7. **`trace` requires a pool argument.** Use `@alkahest.trace(pool)` (or `trace_fn(fn, pool)`). `@alkahest.trace` alone is invalid.
8. **`grad` ≠ `symbolic_grad`.** `symbolic_grad(expr, [x, y])` → `list[Expr]`. `grad(traced_fn)` → `GradTracedFn` (needs `@trace(pool)` first). `jit` accepts `TracedFn` or `GradTracedFn`.
9. **`numpy_eval` expects a `CompiledFn`** (from `compile_expr`), not an `Expr` and not a `TracedFn` — and the arrays are **separate positional arguments**, one per input variable: `numpy_eval(f, xs, ys)`, never `numpy_eval(f, [xs, ys])`. `CompiledFn.__call__` is the opposite: one point as one sequence, `f([1.0, 2.0])`.
10. **Symbols from different pools are incompatible.** Keep one pool per computation graph.
11. **`plot*` functions detect the backend automatically.** Never import matplotlib/plotly in user code just to call `ak.plot` — let alkahest dispatch. Use `backend="plotly"` or `backend="matplotlib"` to force one. Use `plot_svg` when no plotting library is available.
12. **`plot_dag` returns a `graphviz.Source` if the `graphviz` package is installed, otherwise a raw DOT string.** Call `.render()` or `.view()` on the returned object, or pipe the string to `dot -Tpng`.
13. **A refusal is not a negative result.** `E-CAD-001`, `E-LINALG-010`, `E-MAT-004`, `E-SOS-002`, `E-ANSATZ-003`, `E-SMT-003`, `E-PROB-003`, `E-PROB-005` and every `E-BUDGET-*` mean *undecided by this route*. Say so explicitly; do not paraphrase them as "false", "no solution exists", or "not possible". See [Refusal vs verdict](#refusal-vs-verdict--the-distinction-that-matters-most).
14. **`decide` can raise.** Always `try/except ak.CadError`. It is not complete: ≤ 2 variables, ≤ 2 quantifiers, and it refuses at irrational boundary points.
15. **One pool per problem in any loop.** `ExprPool` never reclaims and holding any `Expr` pins the whole pool. Carry `to_dict(mode="compact")` between iterations, not live expressions.
16. **Bound long calls with `context(budget=…)`, not `run_with_wall_fallback`.** The latter joins its worker and so does not bound wall time for an uncooperative callee. Only `integrate` and `limit` honour the cooperative budget and release the GIL.
17. **Do not export radical results to another CAS without evaluating them here first.** Casus-irreducibilis cube roots from `eigenvals()` are correct in Alkahest and wrong under a principal-branch evaluator. An `E-EVAL-009` or an infinite ball is the signal not to export as-is.
18. **`0 · 0⁻¹` is left unevaluated on purpose** (since 3.8). If you see `(0 * 0^-1)` in a result, that is Alkahest declining to give an indeterminate form a value — not a simplifier failure to work around.
19. **`relation_confidence` answers `None` when it cannot see the input precision** (since 3.8), which is the normal case: a decimal string may be an exact rational or a truncated constant, and nothing in it says which. `None` means *not checked*, never *passed* — branch on `if verdict["credible"]:`, not `is not False`. To get a real verdict on a `guess_relation` result computed from truncated decimal strings, pass the digits you trust: `relation_confidence(constants, coeffs, digits=60)` — or, since 3.9.1, declare them on the search itself with `guess_relation(constants, digits=60)`, which is the only way to make it raise `E-PSLQ-004` on input whose precision it cannot see (`precision_bits` is the *search* width, not a claim about the data). Without a declaration only `float` inputs are judged: an `mpmath.mpf` reports the ambient `mp.dps` at the moment it is asked rather than anything about itself, so it is *unknown* like a decimal string. `int` and `Fraction` inputs are judged by **evaluating** the relation in exact arithmetic — `credible` is `False` and `E-PSLQ-005` is raised when `Σ aᵢ·cᵢ ≠ 0`, which is what catches `Fraction(str(x))`-style conversions of a rounded value. After 3.12.0 every relation is also evaluated on the values supplied (`residual_digits`, `excess_digits`): it is `credible: False` unless it cancels to the inputs' precision with `margin_digits` to spare, and a literal's length (a 20-digit string, an `mpf`'s mantissa) caps both the search width and any `digits=` declaration — pass `mpf` values directly rather than `float(x)`, they are searched at their own precision.
20. **`zeilberger` does not claim its order is minimal** (since 3.9). The search visits `(order, degree)` cheapest-first, so it can reach a cheap order-2 probe before an expensive order-1 one; `cert.order_is_minimal` is `False` to say *not established*, never "a lower order exists". Pass `minimal=True` for an order-ascending search that does establish it — *at certificate degree `<= max_degree`*, which is part of the claim and not a detail, since a lower-order relation needing a higher degree is never probed — and it costs the low-order sweep the default plan skips (Franel at `max_degree=16`: 0.23 s → 9.7 s), so claim minimality against the smallest `max_degree` you are willing to state.
21. **`guess_holonomic` returns `None` only for a swept grid, and its verdict is three-valued** (since 3.9). It fits a P-recursive recurrence to exact `int`/`Fraction` terms, but only where the terms *over-determine* the ansatz — twice the unknowns by default — and reports `surplus_terms`, the equations that confirmed the fit without being needed. Too few terms to test the whole grid is `E-HOLO-005`, a refusal, not `None`; recording it as "not holonomic" closes a branch that was never explored. `float` terms are refused outright. **Branch on `guess.status`, and treat `confirmed` as `True`/`False`/`None` rather than a boolean** — `"confirmed"` is the only result. `"singular"` means `guess.singular_indices` is non-empty: the leading coefficient vanishes at those indices *inside the data*, so the fit was unconstrained there, and the overwhelmingly likely cause is a corrupted term the fit absorbed into a root (one typo in an order-2/degree-1 sequence comes back at degree 4 with three roots, `dimension` 1 and 55 surplus equations — every other number perfect). The relation does hold on the terms, and on the clean sequence too, so no re-check finds it; recompute the terms at those indices. `"underdetermined"` means `dimension > 1` — read `guess.basis`, which is every relation the terms admit, rather than `coeffs`, which is an arbitrary member of it.

22. **A `zeilberger` certificate is about the *summand*; `cert.boundary` is what makes it about the *sum*** (since 3.9). `"vanishes"` licenses the homogeneous `Σ_i a_i(n)·S(n+i) = 0`; `"nonzero"` licenses the inhomogeneous `Σ_i a_i(n)·S(n+i) = b(n)` with `b(n)` in `cert.boundary_rhs` — a result, not a refusal; `"unknown"` licenses **nothing** about the sum, and recording the recurrence anyway is how a verified certificate becomes a false theorem (it did, on OEIS A279013). The verdict is about the range in `cert.limits`, which defaults to `k = 0..n` and is echoed back rather than inferred — pass `limits=(k_lo, k_hi)` when you are summing over anything else, because truncating a sum by one term generally flips `"vanishes"` to `"nonzero"`. `cert.boundary_at(k_lo, k_hi)` asks about another range without re-running the search. A verdict is not a claim about every `n`: `cert.boundary_valid_from` is the smallest `n` it holds from, because a declared range can be *empty* there (`k = 3..n−3` runs backwards at `n = 3, 4`, and the returned `b(n)` is false at exactly those `n`; `k = 5..3`, backwards everywhere, is `"unknown"`), and `cert.certificate_poles` lists integer points inside the range where `G = R·F` or the summand is not finite — an interior pole breaks the telescoping in the middle of the sum, so a non-empty list means `"unknown"` no matter how clean the certificate looks. **An endpoint zero is weighed against the `Γ`-in-`n` factors left beside it** (since 3.10): order counting expands in `k`, so a `Γ(a·n + c)^{e>0}` that no longer moves with `k` at the endpoint survives the count, and `0 · ∞` is not `0` — `Σ_{k=0}^{10} C(10,k)·(n−k)!/n!` used to return `"vanishes"` for a boundary worth `1/9!` at `n = 9`, licensing `110·S(11) = 100·S(10)` about two well-defined numbers that differ by exactly that. The refusal is on the pole's *location*, not the factor's shape (a fractional constant term is out of reach; `a > 0` puts the last pole at `n = ⌊−c/a⌋`), so a binomial's `Γ(n+1)` — poles only at `n ≤ −1` — keeps every classical natural boundary, including the Pochhammer `C(10,k)·(n+1)_k` that the `m`-index module (item 31) loses to its blunter shape-based test. What it does cost is `Γ(n−k+1+d)/Γ(n+1)` against a fixed-length range, `C(n−m,k)` for `m > 0` and their kin: `Σ_{k=0}^{n} C(n−3,k)` really does satisfy `S(n+1) = 2·S(n)` from `n = 3` on, and that verdict is now refused outright rather than returned with a narrowed domain.

23. **`asymptotics_from_recurrence` separates what the recurrence *proves* from what the terms *fitted*** (since 3.9). Hand it a `ZeilbergerCertificate`, a `GuessedRecurrence`, or a bare list of coefficient polynomials and it returns `growth_rate` / `polynomial_exponent` — derived by Poincaré–Perron, and **exact** as `growth_rate_exact` / `polynomial_exponent_exact` when the root is rational — plus `connection_constant`, which is **fitted** from the terms and is not implied by the recurrence at all. Quote the constant only with `connection_constant_converged`; `evidence()` returns the two halves under separate `derived` / `fitted` keys for exactly this reason. `verdict != "single_dominant_root"` means the hypotheses failed (`equal_modulus_roots`, `repeated_dominant_root`, `degenerate_leading_coefficient`, `eventually_zero`) and `growth_rate` is `None` — no root is reported as if it had won. `follows_dominant_root is False` is a real answer, not an error: the sequence's dominant component vanishes and it grows more slowly than the recurrence's generic solution.

24. **`q`-sums need `experimental.q_zeilberger`, not `zeilberger`** (since 3.9). Gaussian binomials and `q`-Pochhammer symbols are *not* proper hypergeometric terms in `(n,k)`, so `zeilberger` refuses them with `E-HOLO-001` — correctly, and that refusal is not a statement about the sum. Build the summand with `qbinomial(pool, N, K)` / `qpochhammer(pool, u, d, v)` and call `q_zeilberger(term, q, n, k)`. Three things differ from the classical engine and all three matter: `cert.boundary` is **two-valued** (`"vanishes"` or `"unknown"` — there is no inhomogeneous arm, so an unbounded summand yields no claim at all); the sum it is about is `S(n) = Σ_{k ∈ Z} F(n,k)`, a finite sum over the proved window in `cert.support`; and **`q` is transcendental**, so a verdict is an identity in `Q(q)` and does *not* license specialising `q` to a root of unity — the step `q`-supercongruence work depends on, taken separately by `cert.specialize_at_root_of_unity` (item 29). `cert.sum_term(n0)` gives the exact `q`-series value from the definition of the `q`-Pochhammer symbol, so check a returned recurrence against it rather than trusting the certificate alone. `E-HOLO-024` is a permanent refusal, not a budget one: the input is in the shape of the class but its shift quotient is an infinite product (e.g. `(q; q**2)_k` shifted in `k`).

25. **Evaluate a holonomic sequence mod `p^k` with `ModularRecurrence`, not big integers** (since 3.9). `ModularRecurrence(coeffs, initial, *, rhs=None, start=0).value_mod(n, p, k)` runs `Σ_i a_i(n)·S(n+i) = b(n)` forward in `Z/p^K` — machine words, `O(1)` memory — instead of building an `S(n)` with `Θ(n)` digits and reducing it. `coeffs[i]` is lowest-degree-first, the convention `GuessedRecurrence.coeffs` already returns, so *guess → certify → sweep* composes with no reshaping. `supercongruence_sweep(rec, primes, k, index=…, expect=…)` is the loop; its `sharp` is the only thing a sweep can actually settle (some prime hits `v_p` exactly `k`, so `p^(k+1)` is **false**), and `holds` is falsification failing, not a proof. Measured on Apéry `A(p−1) mod p⁴` for the 237 primes below 1500: 95 ms against 3.47 s for the incremental-binomial route, and the gap widens quadratically.

26. **A singular index is the failure mode to plan for, and it is reported, not hidden** (since 3.9). Stepping forward divides by `a_J(n)`, which need not be a unit mod `p` — for Apéry `a_2(n) = (n+2)³` vanishes at every `n ≡ −2 (mod p)`, exactly the index a sweep crosses to reach `A(p)`. Alkahest measures the total `p`-adic precision loss before computing anything and runs the forward pass at `p^(k+loss)`; `ModularEvaluation.singular_indices()` and `.working_precision` say what it cost. Three refusals, none of which ever return a residue instead: `E-HOLO-006` (modulus not a supported prime power), `E-HOLO-007` (**permanent** — the step has no `p`-adic integer answer: `a_J(n) = 0` there, or the sequence leaves `Z_p` as `H_p = H_{p−1} + 1/p` does), `E-HOLO-008` (**resource** — `k + loss` needs a modulus past `2**62`; record `unknown`, and note that `supercongruence_sweep` puts these in `skipped()` and carries on rather than counting them as successes).

27. **`binomial_mod(a, b, p, k)` is Lucas at `k = 1` and Granville above it** (since 3.9). Cost is `O(p·k³ + log_p(a)·p·k)`, so `a` far larger than `p` is the ordinary case, not the hard one; `b > a` and `b < 0` return `0` rather than raising. Refuses with `E-HOLO-006` for a composite base or `p**k >= 2**62`, and `E-HOLO-008` when the one pass over `1 … p−1` is unaffordable.

28. **Check a fitted recurrence against OEIS with `experimental.novelty.check_novelty` before calling it new** (since 3.9). Build `RecurrenceClaim.from_recurrence(cert_or_guess, var=n)` from a `ZeilbergerCertificate` or `GuessedRecurrence`; it normalises away rescaling, sign flips, index shifts and a common polynomial factor, so `claim_hash` is equal for two presentations of the same relation and different for genuinely different ones. `check_novelty(claim, sources, terms=…)` returns a `NoveltyVerdict` whose `found` is **three-valued**, exactly like `relation_confidence`'s `credible`: `True` a source states the claim, `False` means *not found in the sources actually searched* — not "novel" — and `None` means no source could answer. There is no `novel` attribute anywhere on the type and `bool(verdict)` raises, so `if check_novelty(...):` cannot compile into the overclaim this API exists to prevent; branch on `verdict.status` (`"recorded"`, `"recorded_conjecturally"`, `"not_found"`, `"unavailable"`) or `verdict.found`. `verdict.hedged` is the difference between OEIS stating a recurrence as a theorem and marking it `Conjecture`/`Empirical` — restating the latter is not a result, proving it is. Sources are explicit and there is no default: `OeisCache` (file-backed, offline, what every test in this repository uses) or `OeisWeb` (opt-in, rate-limited, serves its cache first, degrades to `unavailable` rather than raising when there is no network) — pass `[cache]` or `[cache, web]` yourself. `RecurrenceClaim.from_text` parses OEIS's own formula lines and returns `None`, never a guess, for anything outside a homogeneous linear recurrence with polynomial coefficients (a sum, a generating function, a relation between two sequences, an inhomogeneous relation). Four things it also does, each added because the filter came back `not_found` for the Fibonacci recurrence against A000045: (a) it reads the **name** of an entry, which is where OEIS puts the recurrence for the entries defined by one (`Fibonacci numbers: F(n) = F(n-1) + F(n-2)`), reads any single letter as the sequence and juxtaposition as multiplication, and still holds every parsed line to reproducing the entry's own terms; (b) an `OeisWeb` `terms=` search is **paged** — `fmt=json` returns at most ten results and no total count, so one full page gives `exhaustive=False` and hence `unavailable`, never `not_found`, while an `ids=` lookup is exhaustive after one request; (c) `QRecurrenceClaim` is the same normal form and hash for a `q`-recurrence `Σ_i c_i(q, q^n)·u(n+i) = 0` (tagged `q-recurrence/1`, so it cannot collide with the ordinary kind), and since no source here can *state* one, `check_novelty` reports OEIS sources as `unavailable` for it rather than manufacturing a negative; (d) `terms=` is checked against the claim as well as used to search — `verdict.terms_check` is `"holds"`/`"fails"`/`"not_checked"`, and a `"fails"` means the lookup was about a different sequence from the claim (pass `check_novelty(..., start=…)` if `terms[0]` is not `u(0)`).

29. **`cert.specialize_at_root_of_unity(d, n)` is the decision that carries a `q_zeilberger` verdict to `q = ζ_d`, and it is three-valued** (since 3.9). A proved `Q(q)` recurrence does not by itself license setting `q` to a primitive `d`-th root of unity — a coefficient or a sum value can have a pole there, and specialising anyway is the `q`-analogue of the A279013 failure (item 22): a certificate that re-checks perfectly while the specialised claim is false. The hypotheses (no pole in any `a_i(qⁿ)` or `S(n+i)` at `ζ_d`) are decided **exactly**, by polynomial divisibility by `Φ_d(q)` over `Q` in the cyclotomic field `Q(ζ_d) = Q[q]/(Φ_d(q))` — never numerically — and `cyclotomic_polynomial(pool, d)` exposes `Φ_d(q)` itself so a caller can redo the check by hand. `status` is `"specializes"` (proved, and re-checked as an exact identity in `Q(ζ_d)` before being returned), `"obstructed"` (a pole was **exhibited** — `sum_value`/`coefficient` raise, but `sum_valuation(i)` is still available since the negative valuation *is* the obstruction — and this is not a claim the specialised identity is false, only that this route is blocked), or `"unknown"` (the generic boundary verdict was already `"unknown"`, so there is nothing to specialise). Three things a `"specializes"` verdict does **not** by itself mean, each with its own accessor: `is_vacuous` (every coefficient died — always true at `d = 1`, the `q → 1` limit — so the recurrence is `0 = 0`, still true, but empty), `leading_coefficient_survives` (`False` means the specialised recurrence no longer determines the last value from the earlier ones), and `support_shrinks` (`q`-Lucas killing terms — `[2;1]_q = 1 + q` is non-zero in `Q(q)` and zero at `ζ_2` — reported via `effective_support`, which can shrink but never grow). `sum_valuation(i)` is the `q`-supercongruence content itself: the exact integer `v` with `Φ_d(q)^v ∥ S(n+i)`, so `v ≥ r` is precisely `Φ_d(q)^r | S(n)`.

30. **`sos_decompose` tries the full PSD Gram cone and a Reznick multiplier search before refusing, and now certifies Motzkin and Robinson's form too** (since 3.9). Past diagonal dominance (`E-SOS-002` from DSOS alone) it searches the general PSD Gram cone, and past that — when `p` itself is not SOS — tries `(x_1²+…+x_n²)^N·p` for `N = 1..4` and searches *that* cone; a witness for `p < 0` still refuses separately with `E-SOS-003`, unaffected. Every certificate this returns is exact end to end: the numeric search only ever proposes a Gram matrix, which is rounded to nearby rationals and re-expanded to check it equals the target exactly before anything is returned — a `Some`/returned certificate is always sound regardless of what the float search converged to. Budget exhaustion is still `E-SOS-002`, undecided, never "not SOS" — say so, don't paraphrase it as a disproof. **The textbook PSD-not-SOS examples whose multiplier certificates are *singular* Gram matrices sitting exactly on the boundary of the PSD cone** — Motzkin's polynomial and Robinson's form — used to be out of reach for the original annealed alternating-projection search (a diagnosed convergence limitation at tangential PSD-cone intersections, not a soundness bug); the search now also tries Douglas–Rachford splitting with over-relaxation and a facial-reduction step, and with them both examples are found and exactly re-verified. **Correction (2026-08-20):** earlier revisions of this entry said the homogeneous 3-variable Motzkin form "is not classically expected to be SOS at `N = 1` at all" and that reaching it required `N = 2`. That was **false**. `(x²+y²+z²)·(x⁴y²+x²y⁴−3x²y²z²+z⁶)` *is* a sum of squares — that identity is precisely why Motzkin is the standard example of a PSD non-SOS form made SOS by one factor of `Σxᵢ²` — and it now certifies at `N = 1`, together with Choi–Lam. What was missing was not iterations but a **half-Newton-polytope reduction**: `psd_search` now restricts the Gram basis to the lattice points of `½·Newton(p)` (Reznick: every square in every SOS decomposition already has its support there, so nothing is lost), which takes `σ·Motzkin_hom` from a 75-parameter family to an 18-parameter one — the difference between landing `0.96` away from the certificate in parameter space and landing on it exactly. **What's still open:** the Horn/C₅ and C₇ copositivity forms, whose Newton polytopes are already full and whose `N = 1` families (420 and 2646 free parameters) are above `psd_search`'s numeric-search ceiling of 200 — so for those *no multiplier power is searched at all*. `E-SOS-002` now carries a trace of what the search actually did, with `NOT SEARCHED` marking budgets that fired; read it before recording a refusal as exhaustive, because "we did not look" and "we looked and found nothing" share the error code. `E-SOS-002` still means "not found within this search", never "not SOS". `basis_degree` now does reach the multiplier path (it used to be ignored there), or fall back to `alkahest.decide`.
31. **Multi-sums need `experimental.telescope2d` (two bound indices) or `experimental.telescope_md` (any number `m >= 1`), not `zeilberger`** (since 3.9; `telescope_md` since 3.10). `zeilberger`/`q_zeilberger` reach a sum over *one* index; `telescope2d(term, n, j, k)` is the Apagodu–Zeilberger generalization to a proper hypergeometric `F(n,j,k)` with **two** bound indices `j`, `k`, returning `a_0(n), …, a_J(n)` and *two* certificates `cert1`, `cert2` with `Σ_i a_i(n)·F(n+i,j,k) = Δ_j(cert1·F) + Δ_k(cert2·F)`, re-checked exactly in `Q(n,j,k)`. `telescope_md(term, n, [x_1, ..., x_m])` is the same engine generalized to arbitrary `m` — `m = 1` degenerates to a single-sum-shaped search, `m = 2` behaves identically to `telescope2d` (which is now a thin wrapper over it), `m >= 3` is genuinely new — returning `cert.certs()` (a list of `m` certificates, a method not a property since it's a collection) instead of `cert1`/`cert2`. Four real, stated scope limits, not unfinished polish: (1) the certificate ansatz uses a *fixed* denominator built from `F`'s own shift-ratio denominators rather than a minimal Gosper normal form, so a search that finds nothing raises `E-HOLO-041` and does not prove no certificate exists; (2) `cert.boundary_status(j_lo, j_hi, k_lo, k_hi)` / `cert.boundary_status([(lo_1, hi_1), ..., (lo_m, hi_m)])` only accept **constant** (not `n`-dependent) boxes — for a natural range like `j = 0..n`, pick a fixed bound safely larger than any `n` you check and let `F`'s own combinatorial vanishing do the rest, exactly as the module's own worked examples do; (3) the boundary of a box is **`2m` `(m-1)`-dimensional face sums, not `2^m` corner-point evaluations** — a naive corner-evaluation formula is simply wrong — and this version only proves the sufficient (not necessary) condition that each face vanishes identically, so `boundary_status` can return `"unknown"` for a boundary that is genuinely `0` but not by that pointwise route; it never guesses `"vanishes"`. That face criterion is a statement about a *value* of `F`, so `boundary_status` first requires `F` to be provably defined at every integer point of the box **and its `2m` faces**: a pole strictly inside the box (which leaves `S(n)` with no value while the `Q(n,x)` certificate identity verifies happily) and a `gamma(...)^e` factor with `e > 0` whose argument still moves with `n` (not a constant along a face, so not weighed against the `1/gamma` zero — and `0 * inf` is not `0`) are both `"unknown"`. Factors are weighed one at a time, so `gamma(n+k+1)/gamma(n+1)` — a Pochhammer with no pole anywhere — is refused on its numerator alone. There is no inhomogeneous `"nonzero"` verdict yet — an unresolved face is always `"unknown"`; (4) `telescope_md`'s underlying exact linear solve is `O(rows · cols²)` and both grow fast with `m` and the certificate degree bound (measured: `m = 3` at certificate degree 2 already means a ~10,000-row, 245-unknown system taking ~47s to solve *per probe*), so two resource ceilings apply — a single probe above 400 unknowns is refused outright, and total work across every probe at or above 150 unknowns in one search call is capped to 300 — meaning `E-HOLO-041` can also mean "refused by a resource ceiling, not searched and found nothing," which the error message states explicitly; raising `m` or `max_cert_degree` further will not help once a ceiling is the reason. `E-HOLO-040` is the class refusal (not proper hypergeometric in the bound indices), `E-HOLO-042` a malformed call (indices not pairwise distinct, or `indices` empty for `telescope_md`).

32. **A probability quantity is checked before it is returned, and the check has its own error code** (since 3.11). Every `Distribution` method and every `expectation` is verified against numerical quadrature of its own defining integral; one the checker cannot confirm raises `E-PROB-005` rather than arriving with a caveat, so **there is no such thing as an unchecked value from this surface**. Read the four instructions apart: `E-PROB-003` is *this integrator declined* (the message names the integral — hand it to quadrature), `E-PROB-004` is *no closed form exists inside this library's primitives* (the `Gamma`/`Beta` CDFs, the normal quantile, the log-normal characteristic function), `E-PROB-005` is *found and withheld*, and `E-PROB-006` is a **verdict** that the quantity does not exist. Retrying with a wider integration table is the right move for `003` and the wrong move for all the others. The convergence gate behind `006` is *sufficient, not complete*: a divergence it cannot see surfaces as `E-PROB-003`.

33. **A generating function is only true on its strip, and the strip is reported rather than assumed** (since 3.11). `Exponential(lam).moment_generating_function(t)` is `lam/(lam − t)` **for `t < lam`**; outside it the expression is still finite, still plausible and still wrong, so a decidable argument outside the strip raises `E-PROB-006` and an undecidable one publishes the condition on `experimental.prob_side_conditions()` — the same out-of-band channel as `transform_side_conditions()`, and for the same reason: the return value is an `Expr`, so a conditional answer and a theorem look identical at the call site. **A law whose MGF is entire leaves that list empty, so empty means _checked_.** A `LogNormal` has no MGF at all (`E[e^{tX}] = +inf` for every `t > 0`) and raises `E-PROB-006` — a CAS that completes the square anyway returns a clean closed form that is the value of no integral. `probability_generating_function` refuses (`E-PROB-002`) for anything not on the non-negative integers rather than returning the formal `E[exp(X·log z)]`, which is a different function. And there are **no joint laws**: use `expectation_affine` (linearity, which needs no independence) or `variance_affine_independent` (which does, and says so); a product of two variates is `E-PROB-002`, never a guessed covariance.

34. **Differential entropy is not Shannon entropy, and KL divergence is not a distance** (since 3.11). `Distribution.entropy()` is `−Σ p log p` on a discrete support and `−∫ f log f` on a continuous one; the second can be **negative** (`Uniform(0, 1/2).entropy()` is `log(1/2)`, returned rather than clamped) and is **not invariant under a change of variables** — it shifts by `E[log|dx/dy|]`, exactly the `mu` by which a `LogNormal`'s entropy exceeds the underlying `Normal`'s. Never report `h < 0` as a bug. `kl_divergence(P, Q)` is not symmetric and is `+inf` whenever `P` charges a set `Q` gives probability zero — a case that is *gated* rather than merely documented, because the closed form does not fail there: `Uniform(0,1)` against `Uniform(0,1/2)` substituted into `log((b₂−a₂)/(b₁−a₁))` gives a finite **negative** divergence, which Gibbs' inequality forbids. Decidably non-nested supports raise `E-PROB-006`; an undecidable containment is published on `prob_side_conditions()`. `P` and `Q` must be the same family.

35. **Vector-calculus fields are *physical* components, and `vector_laplacian` is not `laplacian` three times** (since 3.11). `experimental.gradient`/`divergence`/`curl`/`laplacian` read and write the local orthonormal frame — the `sympy.vector` convention, "the ρ component" as an engineer means it. `vector_laplacian` is `∇(∇·F) − ∇×(∇×F)`, which equals the componentwise scalar Laplacian **in Cartesian coordinates only**; applying `laplacian` to each physical component of a cylindrical or spherical field silently drops the terms that come from the basis turning (`∇²(φ̂)` is `−φ̂/ρ²`, not `0`), and that trap has no error code because there is a right answer. `Coordinates` has **no constructor taking scale factors**: use `cartesian`/`cylindrical`/`spherical`, or `from_embedding`, which refuses (`E-VEC-004`) a chart it cannot *prove* orthogonal — on a skew chart the formulas still evaluate, to an expression that looks like a divergence and is not one.

36. **A quaternion product is not commutative and `to_axis_angle` can refuse** (since 3.11). `Quaternion(w, x, y, z)` takes four `Expr`s and no pool; `Quaternion.identity(pool)` is the exception. `i*j == k` and `j*i == −k`; `rotate(v)` is the **active** rotation `v ↦ q v q⁻¹`, and `(q1 * q2)` applies `q2` **first**, so `(q1*q2).to_rotation_matrix() == q1.to_rotation_matrix() @ q2.to_rotation_matrix()` — getting that order backwards is a silent wrong answer, not an exception. `to_axis_angle()` raises `E-QUAT-002` for the identity rotation, which genuinely has no axis (every unit vector is one), so do not paper over it with `(0, 0, 1)`; `from_rotation_matrix` raises `E-QUAT-003` for anything it cannot check is a proper rotation, **including any symbolic matrix**, because the branch selection is a comparison between entries.
