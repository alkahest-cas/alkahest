# Alkahest architecture

## Crates and layers

| Path | Role |
|------|------|
| `alkahest-core/` | Rust kernel (all math). Add new algorithms here. The Cargo **package** is `alkahest-cas` (published on [crates.io](https://crates.io/crates/alkahest-cas)); external code writes `alkahest_cas::…` and Cargo commands take `-p alkahest-cas`. `alkahest-py` renames the dependency to `alkahest_core` for its own use — that alias is workspace-local. |
| `alkahest-mlir/` | MLIR dialect and lowering passes. Only touch for codegen work. |
| `alkahest-py/` | PyO3 bindings: the Python classes and functions over the Rust API, their argument conversion and error mapping. `src/lib.rs` holds the core bindings and the module-init function; most newer subsystems have their own `src/<topic>.rs` with a `register(m)` function that `lib.rs` calls. Add new bindings in the topic file (or a new one), not in `lib.rs`. |
| `python/alkahest/` | Pure-Python layer. Use for Python-only utilities (parsing, pretty-printing, pytrees, context manager). |

**Stack (high level):** Rust kernel → FLINT/Arb (polynomials, ball arithmetic) → vendored egglog + colored e-graphs (simplification) → Cranelift/LLVM JIT + MLIR (native and GPU codegen) → PyO3 → Python.

## Stable vs experimental API

**What we promise** (the policy in
[`docs/mdbook/src/stability.md`](docs/mdbook/src/stability.md)):

- **Rust stable surface:** the re-exports in `alkahest_cas::stable` (the `pub mod stable { … }` block in `alkahest-core/src/lib.rs`).
- **Python stable surface:** `alkahest.__all__` in `python/alkahest/__init__.py`.
- Experimental / unstable APIs go under `alkahest_cas::experimental` and `alkahest.experimental`.

**What CI enforces** (`.github/workflows/alkahest-semver-check.yml`) is stricter
than the promise on the Rust side:

- `cargo semver-checks check-release -p alkahest-cas --baseline-rev origin/main`, with all features, checks **every public item of the crate** against `main` — every `pub mod`, the crate-root re-exports and `experimental` included, not only `stable`. Removing or renaming a `pub` item, changing a signature or changing a `pub` struct's fields fails the PR. So the whole Rust public API evolves additively; use `pub(crate)` for anything that is not meant to be public.
- `scripts/check_api_freeze.py origin/main` requires `alkahest.__all__` to be append-only. Names outside `__all__` (`alkahest.experimental`, native symbols not listed) are not checked.

## Resource model — read this before writing a long-running loop

`ExprPool` is an **append-only** hash-consed arena (a `boxcar::Vec` of nodes plus a
sharded index of ids into it; each node is stored once). There is no `clear`, no `truncate`, no refcount and no GC: **the only
way to reclaim interned nodes is to drop the whole pool.** Every `Expr`, `Matrix`,
`Series` and `DerivedResult` holds a *strong* reference to its pool, so retaining one
result retains every node ever interned alongside it.

Consequences that matter at the architecture level:

- Growth on a shared pool is **linear and unbounded** — roughly 200 bytes of resident
  memory per interned node — while per-call time stays **flat**. The failure mode is a
  clean OOM with no latency warning beforehand.
- `PyExprPool` exposes no `__len__`/`stats`, so the growth is not observable from Python.
- The supported pattern is therefore **one pool per problem**, dropped when the problem
  is done. This is documented for users in
  [`docs/mdbook/src/budgets.md`](docs/mdbook/src/budgets.md#exprpool-never-reclaims).

Budget state is **thread-local** (`budget::STACK`); the cancellation flag is
**process-wide** (`budget::CANCELLED`). Anything surprising about budgets and threads
follows from that asymmetry.

## Key files

| Path | Purpose |
|------|---------|
| `alkahest-core/src/lib.rs` | Crate root: module declarations, crate-root re-exports, and the `stable` and `experimental` modules (inline, not separate files) |
| `alkahest-core/src/kernel/mod.rs` | `ExprPool`, `ExprData`, `ExprId` |
| `alkahest-core/src/errors/codes.rs` | `REGISTRY` of every `E-SUBSYSTEM-NNN` code with its remediation text |
| `alkahest-core/src/primitive/` | `PRIMITIVE_REGISTRY`: named functions and their derivative / numeric / codegen rules |
| `alkahest-py/src/lib.rs` | Core PyO3 bindings and the `#[pymodule]` init that calls each topic file's `register` |
| `alkahest-py/src/<topic>.rs` | Per-subsystem bindings (`pde*.rs`, `fex.rs`, `many_body.rs`, `units.rs`, `tensor.rs`, `group.rs`, …) |
| `python/alkahest/__init__.py` | Python package root and `__all__` |
| `scripts/check_api_freeze.py` | CI guard: `alkahest.__all__` is append-only |
| `scripts/check_error_codes.py` | CI guard: error codes used in Rust ↔ `REGISTRY` ↔ docs, Python exception classes |

## Directory layout

`alkahest-core/src/` holds one directory (or file) per subsystem. Modules marked
*(groebner)* are compiled only with that feature.

```
alkahest/
├── alkahest-core/         # Rust kernel (published as the alkahest-cas crate)
│   ├── src/
│   │   ├── lib.rs         # crate root; `stable` and `experimental` modules live here
│   │   ├── kernel/        # hash-consed expression DAG, ExprPool (append-only: see note)
│   │   ├── parse.rs       # Pratt expression parser (parse / ParseError)
│   │   ├── pattern/       # pattern matching for rewrite rules
│   │   ├── deriv/         # DerivationLog / DerivedExpr: the step log every result carries
│   │   ├── errors/        # the E-*-NNN code registry (codes.rs) — every code lives here
│   │   ├── budget/        # cooperative wall/step budget + process-wide cancel flag
│   │   ├── primitive/     # primitive registration system (PRIMITIVE_REGISTRY)
│   │   ├── special.rs     # real special-function kernels shared by primitives and balls
│   │   ├── flint/         # FLINT bindings (layer 0)
│   │   ├── poly/          # UniPoly, MultiPoly, RationalFunction, factoring, Gröbner, real roots
│   │   ├── ideal/         # primary decomposition and radicals (groebner)
│   │   ├── modular/       # modular / CRT framework
│   │   ├── numfield/      # algebraic number fields ℚ[x]/(f)
│   │   ├── number_theory/ # integer number theory over fmpz
│   │   ├── lattice/       # LLL and exact lattice invariants
│   │   ├── ffield/        # linear algebra over GF(q)
│   │   ├── coding/        # linear codes, weight enumerators, Delsarte LP bounds
│   │   ├── group/         # permutation groups
│   │   ├── fpgroup/       # finitely presented groups
│   │   ├── matgroup/      # matrix groups over GF(q)
│   │   ├── character/     # conjugacy classes and character tables
│   │   ├── stabilizer/    # Pauli groups and stabilizer codes
│   │   ├── algebra/       # noncommutative algebras: Pauli / Clifford rules, ladder operators
│   │   ├── simplify/      # rule engine + e-graph simplification (egglog)
│   │   ├── diff/          # symbolic, forward- and reverse-mode differentiation
│   │   ├── integrate/     # symbolic integration (Risch, heuristics, definite integrals)
│   │   ├── funcfield/     # function fields of curves: divisors, Pic⁰, Riemann–Roch
│   │   ├── calculus/      # series / limits / Euler–Maclaurin asymptotics
│   │   ├── sum/           # symbolic summation and products (Gosper, rsolve, hypergeometric series)
│   │   ├── holonomic/     # creative telescoping, P-recursive certificates
│   │   ├── transform/     # integral and discrete transforms (Laplace, Fourier, Z, …)
│   │   ├── specfun/       # Bessel, Airy, zeta, polylogarithm
│   │   ├── orthopoly/     # orthogonal polynomials, spherical harmonics, Clebsch–Gordan
│   │   ├── theta/         # Riemann theta, modular and Weierstrass functions
│   │   ├── matrix/        # linear algebra; three-valued zero test (E-LINALG-010/E-MAT-004)
│   │   ├── vector/        # vector calculus in orthogonal curvilinear coordinates
│   │   ├── tensor/        # metric → Christoffel symbols → curvature
│   │   ├── units/         # physical units and dimensional analysis
│   │   ├── prob/          # probability distributions and expectations
│   │   ├── logic/         # Formula, Boolean simplification, BDDs, SMT-LIB emitter
│   │   ├── real/          # CAD real quantifier elimination, SOS/Positivstellensatz
│   │   ├── linprog/       # exact LP / MILP over ℚ with certificates
│   │   ├── solver/        # polynomial solving: Gröbner triangular, regular chains, homotopy (groebner)
│   │   ├── diffalg/       # Rosenfeld–Gröbner / differential elimination (groebner)
│   │   ├── ode/           # ODE representation and dsolve
│   │   ├── dae/           # DAE analysis and index reduction
│   │   ├── hybrid/        # event handling for hybrid dynamical systems
│   │   ├── acausal/       # acausal component modelling (ports, connection equations)
│   │   ├── pde/           # PDE stack: classify, pdsolve, separation, Green's functions, symmetries, method of lines
│   │   ├── many_body/     # fermionic antisymmetry, Slater determinants
│   │   ├── fex/           # Finite Expression Method evaluation engine (experimental)
│   │   ├── ball/          # Arb ball arithmetic
│   │   ├── validated/     # Taylor models, validated ODEs, rigorous bounds over a box
│   │   ├── numeric/       # numeric helpers (integer relations)
│   │   ├── eval/          # unified evaluation facade (f64, complex, flat programs)
│   │   ├── horner/, horner.rs # multivariate Horner schemes and C emission
│   │   ├── jit/           # Cranelift / LLVM JIT, NVPTX, batch interpreter
│   │   ├── stablehlo/     # StableHLO / XLA bridge
│   │   ├── lean/          # Lean 4 certificate export (reflective-kernel certificates)
│   │   ├── plot/          # SVG polyline + Graphviz DOT renderers (dependency-free)
│   │   └── experimental/  # internals backing `alkahest_cas::experimental` (Merkle pool)
│   ├── tests/             # Rust integration tests
│   ├── examples/          # Rust examples and micro-benchmarks
│   └── benches/           # criterion benchmarks
├── alkahest-mlir/         # MLIR dialect and lowering passes
├── alkahest-py/           # PyO3 bindings (Rust side): lib.rs + one file per topic
├── python/alkahest/       # Python package
│   ├── __init__.py        # package root and __all__
│   ├── alkahest.pyi       # type stubs for the native module
│   ├── exceptions.py      # Python exception hierarchy (overlaid by native classes)
│   ├── _parse.py, _pretty.py # parsing and pretty-printing
│   ├── _plot.py           # plotting: plot, plot3d, plot_parametric, plot_implicit, …
│   ├── _transform.py      # trace, grad, jit decorators
│   ├── _pytree.py         # JAX-style pytree flattening
│   ├── _context.py        # context manager and defaults
│   ├── _budget.py         # Budget, request_cancel, run_with_wall_fallback
│   ├── _batch.py          # batch_map / batch_map_iter / *_many (budget-propagating)
│   ├── _certificates.py   # certificate coverage ledger, certifiable()
│   ├── ansatz.py          # parametric families + fit/certify  (public: alkahest.ansatz)
│   ├── crosscheck.py      # differential testing against an external CAS oracle
│   ├── smt.py             # SMT-LIB export and z3/cvc5 bridge
│   ├── research.py        # claim graphs / session provenance
│   ├── fex.py, _fex_*.py  # alkahest.fex: FEX search, finalize, many-body, VMC
│   ├── units.py, tensor.py, controls.py, lattice.py, modular.py, number_theory.py
│   ├── pari.py            # optional PARI/GP bridge (number fields, elliptic curves)
│   ├── lean_oracle.py     # witness oracle for the Lean `alkahest_check` tactic
│   ├── playground/        # `python -m alkahest.playground`: local Math-tab server
│   ├── rl/                # RL environments and reward functions
│   └── experimental/      # unstable API surface (PDE, many-body, numeric_pde, …)
├── lean/                  # Lean 4 package: Alkahest.Kernel (reflective checker), Alkahest.Tactic
├── examples/              # runnable end-to-end examples
│   └── rust_quickstart/   # self-contained Cargo project for alkahest-cas
├── tests/                 # Python test suite (pytest + hypothesis), silent-error gate
├── benchmarks/            # Python benchmarks and competitor comparisons
├── fuzz/                  # AFL++ fuzz targets
├── docs/                  # mdBook and Sphinx documentation
├── website/               # landing page (alkahest-cas.github.io)
│   └── src/               # index.html + styles.css source (deployed via CI)
├── demo-playground/       # web demo app (Math tab, notebook, recording CLI)
├── alkahest-skill/        # Skill for AI to use alkahest
├── agent-benchmark/       # benchmark for comparing AI use of alkahest vs other CAS
├── recipes/               # integration recipes (e.g. RL reward for verl)
├── vendor/                # vendored egglog
└── scripts/               # CI helpers (API freeze check, error codes, precheck, doc blocks)
```
