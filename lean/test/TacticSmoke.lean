-- Tests for the `alkahest_check` tactic without an oracle
-- (`lake env lean test/TacticSmoke.lean`, run in CI). Goals that need kernel
-- relations are closed by `alkahest_check using w` with a pasted witness
-- (generated once by `alkahest_check?` / `python -m alkahest.lean_oracle`);
-- everything else by the tactic's own relation-free witness.
import Alkahest.Tactic

/-! ## Derivatives, relation-free -/

example (x : ℝ) (hx : x ≠ 0) : HasDerivAt (fun y => Real.log y) x⁻¹ x := by
  alkahest_check

example (x : ℝ) (hx : 0 < x) : HasDerivAt (fun y => Real.log y) (1 / x) x := by
  alkahest_check

example (x : ℝ) (hx : x ≠ 0) : HasDerivAt (fun y => Real.log |y|) x⁻¹ x := by
  alkahest_check

example (x : ℝ) : HasDerivAt (fun y => y ^ 3 + 2 * y) (3 * x ^ 2 + 2) x := by
  alkahest_check

example (x : ℝ) (hx : 0 < x) : deriv (fun y => Real.sqrt y) x = 1 / (2 * Real.sqrt x) := by
  alkahest_check

example (x : ℝ) :
    HasDerivAt (fun y => Real.exp (Real.sin y)) (Real.cos x * Real.exp (Real.sin x)) x := by
  alkahest_check

example (x a : ℝ) : HasDerivAt (fun y => Real.exp (a * y)) (a * Real.exp (a * x)) x := by
  alkahest_check

example (x : ℝ) : deriv (fun y => Real.arctan y) x = 1 / (1 + x ^ 2) := by
  alkahest_check

example (x : ℝ) (h : x ^ 2 - 1 ≠ 0) :
    HasDerivAt (fun y => Real.log (y ^ 2 - 1)) (2 * x / (x ^ 2 - 1)) x := by
  alkahest_check

example (x : ℝ) (h1 : -1 < x) (h2 : x < 1) :
    HasDerivAt (fun y => Real.arcsin y) (1 / Real.sqrt (1 - x ^ 2)) x := by
  alkahest_check

-- hypotheses given as a conjunction
example (x : ℝ) (h : 0 < x ∧ x < 1) :
    HasDerivAt (fun y => Real.log y + Real.log (1 - y)) (1 / x - 1 / (1 - x)) x := by
  alkahest_check

example (x : ℝ) (hx : 0 < x) :
    HasDerivAt (fun y => Real.sqrt (y ^ 2 + 1) * Real.exp y)
      (x / Real.sqrt (x ^ 2 + 1) * Real.exp x + Real.sqrt (x ^ 2 + 1) * Real.exp x) x := by
  alkahest_check

example (x : ℝ) :
    deriv (fun y => Real.sin (y ^ 2) * Real.cos y) x =
      2 * x * Real.cos (x ^ 2) * Real.cos x - Real.sin (x ^ 2) * Real.sin x := by
  alkahest_check

/-! ## Identities, relation-free -/

example (a b : ℝ) : (a + b) ^ 2 = a ^ 2 + 2 * a * b + b ^ 2 := by
  alkahest_check

example (x : ℝ) : Real.exp x * Real.exp x = Real.exp x ^ 2 := by
  alkahest_check

-- subterms outside the fragment are atoms
example (f : ℝ → ℝ) (t : ℝ) : (f t + 1) ^ 2 - f t ^ 2 = 2 * f t + 1 := by
  alkahest_check

-- inverses of monomials distribute (`(2x)⁻¹ = x⁻¹/2`, true even at 0 in Lean's ℝ)
example (x : ℝ) : 1 / (2 * x) + 1 / (2 * x) = x⁻¹ := by
  alkahest_check

/-! ## Identities with a pasted witness -/

-- `sin² + cos² = 1`: the atoms `x, sin x, cos x`, the relation `pyth x`, cofactor `1`
example (x : ℝ) : Real.sin x ^ 2 + Real.cos x ^ 2 = 1 := by
  alkahest_check using ⟨[⟨.var 0, .zero⟩, ⟨.fn .sin, .var 0⟩, ⟨.fn .cos, .var 0⟩],
    [.pyth (.var 0)], [[([], 1, 1)]]⟩

/-! ## Rejections -/

-- (`fail_if_success` hides its body from the unused-variable linter)
set_option linter.unusedVariables false

-- a false derivative
example (x : ℝ) : True := by
  fail_if_success have : HasDerivAt (fun y => Real.sin y) (Real.sin x) x := by alkahest_check
  trivial

-- a missing domain hypothesis (log needs `x ≠ 0`)
example (x : ℝ) : True := by
  fail_if_success have : HasDerivAt (fun y => Real.log y) x⁻¹ x := by alkahest_check
  trivial

-- a false identity
example (x : ℝ) : True := by
  fail_if_success have : Real.sin x = Real.cos x := by alkahest_check
  trivial

-- a goal outside the supported shapes
example (x : ℝ) : True := by
  fail_if_success have : x ≤ x ^ 2 + 1 := by alkahest_check
  trivial

-- a function of the variable outside the fragment (`Real.exp` of an opaque `f y`)
example (f : ℝ → ℝ) (x : ℝ) : True := by
  fail_if_success have : HasDerivAt (fun y => f y) (f x) x := by alkahest_check
  trivial

-- without an oracle and without a witness, an identity that needs a relation is not proved
example (x : ℝ) : True := by
  fail_if_success have : Real.sin x ^ 2 + Real.cos x ^ 2 = 1 := by alkahest_check
  trivial

-- a witness that does not prove the claim is rejected by the kernel checker
example (x : ℝ) : True := by
  fail_if_success
    have : Real.sin x ^ 2 + Real.cos x ^ 2 = 2 := by
      alkahest_check using ⟨[⟨.var 0, .zero⟩, ⟨.fn .sin, .var 0⟩, ⟨.fn .cos, .var 0⟩],
        [.pyth (.var 0)], [[([], 1, 1)]]⟩
  trivial
