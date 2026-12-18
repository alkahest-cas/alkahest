# Release notes

Brief, user-facing notes per release, newest first: new capabilities,
behaviour changes to plan for, and notable fixes. Per-change detail lives in
the pull requests (each PR body carries a "Release note" section) and in git
history. See [CONTRIBUTING.md](CONTRIBUTING.md#release-notes) for how this
file is maintained.

## Unreleased

## 3.16.0 — 2026-12-05

- **Many-body systems over a symbolic particle number `N` (experimental).**
  `pair_sum`, `pair_product`, `many_body_laplacian` and `verify_many_body`
  prove `Hψ = Eψ` for every `N` (Calogero–Moser, Calogero–Sutherland, coupled
  oscillators), with an exact concrete-`N` cross-check. New error codes
  `E-MB-*`.
- **Fermions and energy bounds.** `exchange_symmetry`,
  `exchange_symmetry_symbolic`, `SlaterDeterminant`, `SlaterJastrow`,
  `verify_eigenstate` and a parallel float64 `SlaterJastrowEvaluator`;
  `rayleigh_bound`, `temple_bound` and `weinstein_bound` enclose energies of
  trial wavefunctions rigorously (Monte Carlo only on request, and labelled as
  not a bound).
- **`alkahest.fex` many-body search:** pooled leaves `R`, `R2`, `P`, `P2`,
  `Problem.many_body`, `lift_many_body` (fits at several `N` lifted to a result
  proved for every `N`), variational Monte Carlo (`loss="vmc"`, `vmc_search`)
  and Kato cusp checks.
- **Lean:** the reflective kernel certifies definite integrals
  (`defint_sound`) and special-function / rational-power integrands (`erf`,
  `Si`, `Ei`, `Li₂`, Fresnel, `x^(1/q)`, …); the new `alkahest_check` tactic
  closes your own Lean goals with Alkahest as witness oracle. Tactic
  certificates now spell `π` as `Real.pi` (those with a `π` endpoint did not
  compile).
- **Changed — plan for these:** definite-integral certificates (and indefinite
  ones using `erf`, `erfi`, `Si` or rational powers) import `Alkahest.Kernel`,
  so they need `lake build Alkahest`, not Mathlib alone. Nested
  `alkahest.context()` blocks inherit the outer settings (an inner
  `context(precision=...)` no longer drops `require_certificate`, the budget or
  the assumptions). An unknown domain name such as `"postive"` raises
  `ValueError` instead of meaning `Real`. Acausal models obey Kirchhoff's
  current law at every node (new `alkahest.ground`; equation counts change).
- **New refusals instead of wrong answers:** `separation_solve` on incomplete
  or duplicated initial data (`E-PDE-202`/`E-PDE-203`), `compile_expr` on a
  `RootSum` or any node it cannot evaluate (`E-JIT-006`, was `NaN`
  everywhere), `ode_integrate_rk45` at a singularity (`E-ODE-021`); a verdict
  computed from no checks is `unverified`; Lean certificates need at least one
  numerically checked sample point.
- **Fixed wrong answers:** matrix rank, inverse and nullspace treated named
  constants (`GoldenRatio`, …) as variables; `limit` assumed `exp(z) > 0` for
  complex `z`; `simplify` folded `log(exp(f))` for complex `f`;
  `smith_form_poly` returned a non-unimodular `V`; `integrate` reported "no
  elementary antiderivative" when one algebraic constant was spelled through
  different radicals (`√2` and `√8`); PARI claimed infinite order for
  undecided points; `residue` at complex points beyond 2⁶³.
- **Project:** `CHANGELOG.md` is replaced by this file (history up to 3.15.1:
  `git show v3.15.1:CHANGELOG.md`); `alkahest.exceptions` exposes all native
  exception classes (`FexError`, `TensorError`, `UnitError`, …).

## 3.15.1 — 2026-11-28

- **Performance regressions of 3.15.0 undone:** compiling a large expression is
  back to 3.14 speed (`jit_compile_large` 0.27 s, was 1.08 s) with bit-identical
  results, and `integrate` no longer repeats verification work inside one call.
- **New extra:** `pip install "alkahest[fex]"` installs NumPy for `alkahest.fex`.
- **Changed:** `import alkahest.fex` without NumPy raises an `ImportError` that
  names the extra.

## 3.15.0 — 2026-11-27

- **Experimental PDE solver stack** in `alkahest.experimental`:
  `classify_pde`, `pdsolve` (first-order by characteristics; second-order
  canonical forms and Laplace cascade), Sturm–Liouville and transform methods,
  separation of variables, Green's functions, Lie symmetries and conservation
  laws, exact stencils / von Neumann analysis, and a compiled method of lines.
  Symbolic answers are verified by substitution.
- **`alkahest.fex`** (experimental): a Finite Expression Method engine whose
  fits `finalize` turns into exact closed forms proved for symbolic dimension.
- **Lean:** toolchain moves to Lean 4 / Mathlib v4.36.0; integration
  certificates default to the verified reflective kernel `Alkahest.Kernel`.
- **Integration:** 170/171 Rubi hard-tier problems answered (135 in 3.14.0);
  real-valued logarithms from every route.
- **ODEs:** `dsolve` gains Airy, Bessel, elliptic (℘, Jacobi), autonomous and
  Lagrange equations, with exact characteristic roots.
- **Performance:** Gröbner bases over ℚ 7–11× faster (lex in shape position
  6–9×); compiled polynomials ~1.5× faster via multivariate Horner schemes;
  `horner()` added.
- **Fixed:** false `E-INT-004` "non-elementary" certificates for integrands
  written with `exp`/`log` identities.

## 3.14.0 — 2026-11-11

- **Python 3.10 is the minimum** (3.13.2 was the last release with 3.9 wheels).
- **macOS is Apple Silicon only;** a source build for an Intel Mac stops with a
  clear message.
- **PyO3 0.21 → 0.30:** Python 3.13 and 3.14 supported natively.
- **Changed:** `Fraction(1, 2) ** x` has a float base again on Python 3.10–3.11
  (no stack-frame inspection); use `pool.rational(1, 2) ** x` for an exact base.

## 3.13.2 — 2026-11-11

- **macOS wheels bundle FLINT, GMP and MPFR** (macOS 11+), so `import alkahest`
  works without Homebrew.
- **New wheels:** Linux aarch64, plus a source distribution on PyPI.
- **Fixed:** `GroebnerBasis.compute_f5` could return a non-Gröbner basis marked
  `proved`.
- **Fixed:** SMT export treated `π` and other named constants as free variables
  (`pi > 4` came back `sat`); `to_sympy` had the same problem for `π`.
- `integrate` honours its wall budget on inputs that used to hang; more result
  types (`ArbBall`, `EvaluationResult`, …) pickle.

## 3.13.1 — 2026-11-08

- **Fixed:** the 3.13.0 Linux x86_64 wheels crashed with `SIGILL` on CPUs
  without AVX-512. If you installed 3.13.0 on Linux, upgrade.

## 3.13.0 — 2026-11-05

- **Launch release:** fixes every silent wrong answer, crash and hang found by
  the pre-launch usage evaluations (dropped `real_roots`, false
  non-elementary proofs, false divergence claims, `GoldenRatio` identities
  proved non-zero, …).
- **SymPy-style surface:** `ak.pi`, `ak.E`, `ak.I`, `ak.oo`, `ak.factor`,
  `ak.expand`, `2**x`, `ak.sin(2)`, picklable results.
- **Gröbner bases over ℚ are multimodular** (grevlex) with modular FGLM for lex;
  each basis reports `proof_status` (`"proved"` / `"probabilistic"`), and "no
  solutions" is always proved.
- **New layers:** tensors (`Metric`), units, controls, linear/integer
  programming (`linprog`, `milp`), validated ODE integration, orthogonal
  polynomials and many special functions, optional `alkahest.pari`.
- **Python 3.14 wheels;** every code block on the docs site runs in CI;
  `python -m alkahest.playground` serves the Math playground locally.

## Older releases

Releases up to 3.12.0 were documented in `CHANGELOG.md`, which was removed
after 3.15.1; it remains in git history (`git show v3.15.1:CHANGELOG.md`).
See also the [GitHub releases](https://github.com/alkahest-cas/alkahest/releases)
and the release tags.
