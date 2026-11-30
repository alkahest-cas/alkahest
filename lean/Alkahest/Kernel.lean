/-
Alkahest algebraic kernel: reflective certificate checking.

A certificate is *data* — an `AExpr` claim plus a witness (atom table,
relations, cofactors) — that a verified Boolean checker decides; one soundness
theorem per checker turns `check data = true` into the mathematical statement.

* `Alkahest.Kernel.Special` — special functions (`erf`, `Si`, `Ei`, `Li₂`, …) by their
  integrals, with their derivatives
* `Alkahest.Kernel.Expr`  — the AST, real semantics, side conditions
* `Alkahest.Kernel.Poly`  — sparse ℚ-polynomials with kernel-reducible arithmetic
* `Alkahest.Kernel.Norm`  — normal forms in atoms (atom table, inverse handling)
* `Alkahest.Kernel.Sign`  — sign / domain-condition checker
* `Alkahest.Kernel.Deriv` — symbolic derivative `D` and `HasDerivAt` soundness
* `Alkahest.Kernel.Rel`   — atom relations (`sin² + cos² = 1`, `u·u⁻¹ = 1`, …)
* `Alkahest.Kernel.Check` — `checkEq`, `checkIntegral` and their soundness
* `Alkahest.Kernel.Pde`   — `checkPde`: PDE residuals on the jet `(u, Δu, ∇u)`
* `Alkahest.Kernel.DefInt` — `checkDefInt`: definite integrals (interval FTC with a
  rational interval decider for side conditions on `[a, b]`)
-/
import Alkahest.Kernel.Check
import Alkahest.Kernel.Pde
import Alkahest.Kernel.DefInt
