-- The online mode of `alkahest_check`: the tactic sends the reified goal to
-- Alkahest (`python3 -m alkahest.lean_oracle`) and checks the witness it returns
-- with `decide +kernel`. Run in CI after the Python package is built
-- (`lake env lean test/TacticOracle.lean`); the offline tests are in
-- `test/TacticSmoke.lean`.
import Alkahest.Tactic

set_option alkahest.oracle "python3 -m alkahest.lean_oracle"

/-! ## Goals that need kernel relations -/

-- sin² + cos² = 1
example (x : ℝ) : Real.sin x ^ 2 + Real.cos x ^ 2 = 1 := by
  alkahest_check

-- u · u⁻¹ = 1 under the hypothesis u ≠ 0
example (x : ℝ) (h : x + 1 ≠ 0) : x / (x + 1) + 1 / (x + 1) = 1 := by
  alkahest_check

example (x : ℝ) (h : x ≠ 0) (h' : x - 1 ≠ 0) : 1 / (x - 1) - 1 / x = 1 / (x * (x - 1)) := by
  alkahest_check

-- addition formulas
example (x : ℝ) : Real.sin (2 * x) = 2 * Real.sin x * Real.cos x := by
  alkahest_check

example (x : ℝ) : Real.cos (2 * x) = 1 - 2 * Real.sin x ^ 2 := by
  alkahest_check

example (x : ℝ) : Real.exp (2 * x) = Real.exp x ^ 2 := by
  alkahest_check

example (x : ℝ) : Real.cosh x ^ 2 - Real.sinh x ^ 2 = 1 := by
  alkahest_check

-- derivatives whose check needs relations
example (x : ℝ) (hx : 0 < x) : HasDerivAt (fun y => y * Real.log y - y) (Real.log x) x := by
  alkahest_check

example (x : ℝ) (h : Real.cos x ≠ 0) :
    HasDerivAt (fun y => Real.tan y) (1 + Real.tan x ^ 2) x := by
  alkahest_check

example (x : ℝ) (h : 0 < x) :
    deriv (fun y => Real.sqrt y * Real.sqrt y) x = 1 := by
  alkahest_check

example (x : ℝ) : HasDerivAt (fun y => Real.sin y ^ 2) (Real.sin (2 * x)) x := by
  alkahest_check

example (x : ℝ) :
    HasDerivAt (fun y => Real.log (Real.exp y + 1)) (Real.exp x / (Real.exp x + 1)) x := by
  alkahest_check

-- special functions: the relation `erfc = 1 - erf`, and the Fresnel constructor names
example (x : ℝ) : Alkahest.Kernel.erfc x + Alkahest.Kernel.erf x = 1 := by
  alkahest_check

example (x : ℝ) (hx : x ≠ 0) :
    HasDerivAt (fun y => y * Alkahest.Kernel.Si y + Real.cos y) (Alkahest.Kernel.Si x) x := by
  alkahest_check

example (x : ℝ) :
    HasDerivAt (fun y => Alkahest.Kernel.fresnelS y * Alkahest.Kernel.fresnelC y
        + (Real.sin y ^ 2 + Real.cos y ^ 2))
      (Real.sin (Real.pi * x ^ 2 / 2) * Alkahest.Kernel.fresnelC x
        + Alkahest.Kernel.fresnelS x * Real.cos (Real.pi * x ^ 2 / 2)) x := by
  alkahest_check

/-! ## The oracle cannot make a false claim true -/

set_option linter.unusedVariables false

example (x : ℝ) : True := by
  fail_if_success have : Real.sin x ^ 2 + Real.cos x ^ 2 = 2 := by alkahest_check
  trivial

-- the identity holds only where x + 1 ≠ 0: without the hypothesis it is refused
example (x : ℝ) : True := by
  fail_if_success have : x / (x + 1) + 1 / (x + 1) = 1 := by alkahest_check
  trivial

example (x : ℝ) : True := by
  fail_if_success have : HasDerivAt (fun y => Real.cos y) (Real.sin x) x := by alkahest_check
  trivial
