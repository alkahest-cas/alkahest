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

/-! ## Special functions (`Alkahest.Kernel.Special`), relation-free -/

example (x : ℝ) : HasDerivAt (fun y => Alkahest.Kernel.erf y)
    (2 / Real.sqrt Real.pi * Real.exp (-x ^ 2)) x := by
  alkahest_check

example (x : ℝ) : deriv (fun y => Alkahest.Kernel.erfc y) x =
    -(2 / Real.sqrt Real.pi * Real.exp (-x ^ 2)) := by
  alkahest_check

example (x : ℝ) : HasDerivAt (fun y => Alkahest.Kernel.erfi y)
    (2 / Real.sqrt Real.pi * Real.exp (x ^ 2)) x := by
  alkahest_check

example (x : ℝ) (hx : x ≠ 0) : HasDerivAt (fun y => Alkahest.Kernel.Si y) (Real.sin x / x) x := by
  alkahest_check

example (x : ℝ) (hx : 0 < x) : HasDerivAt (fun y => Alkahest.Kernel.Ci y) (Real.cos x / x) x := by
  alkahest_check

example (x : ℝ) (hx : x ≠ 0) :
    HasDerivAt (fun y => Alkahest.Kernel.Shi y) (Real.sinh x / x) x := by
  alkahest_check

example (x : ℝ) (hx : 0 < x) :
    HasDerivAt (fun y => Alkahest.Kernel.Chi y) (Real.cosh x / x) x := by
  alkahest_check

example (x : ℝ) : HasDerivAt (fun y => Alkahest.Kernel.fresnelS y)
    (Real.sin (Real.pi * x ^ 2 / 2)) x := by
  alkahest_check

example (x : ℝ) : HasDerivAt (fun y => Alkahest.Kernel.fresnelC y)
    (Real.cos (Real.pi * x ^ 2 / 2)) x := by
  alkahest_check

-- a composition: `Ei (eʸ)` is differentiable everywhere, since `0 < eʸ`
example (x : ℝ) : HasDerivAt (fun y => Alkahest.Kernel.Ei (Real.exp y))
    (Real.exp (Real.exp x) / Real.exp x * Real.exp x) x := by
  alkahest_check

example (x : ℝ) (h0 : 0 < x) (h1 : x - 1 ≠ 0) :
    HasDerivAt (fun y => Alkahest.Kernel.li y) (Real.log x)⁻¹ x := by
  alkahest_check

example (x : ℝ) (h0 : x ≠ 0) (h1 : x < 1) :
    HasDerivAt (fun y => Alkahest.Kernel.dilog y) (-(Real.log (1 - x) / x)) x := by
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

-- The witnesses below are `alkahest_check?`'s suggestions, pasted verbatim
-- (`set_option alkahest.oracle "python3 -m alkahest.lean_oracle"`).

-- `u · u⁻¹ = 1` for `u = x + 1`, which needs the hypothesis
example (x : ℝ) (h : x + 1 ≠ 0) : x / (x + 1) + 1 / (x + 1) = 1 := by
  alkahest_check using ⟨[⟨(.var (nat_lit 0)), .zero⟩,
        ⟨.inv, (.add (.var (nat_lit 0)) .one)⟩],
        [(.inv (.add (.var (nat_lit 0)) .one))],
        [[([], Int.ofNat (nat_lit 1), nat_lit 1)]]⟩

-- `sin (x + x) = sin x cos x + cos x sin x`
example (x : ℝ) : Real.sin (2 * x) = 2 * Real.sin x * Real.cos x := by
  alkahest_check using ⟨[⟨(.var (nat_lit 0)), .zero⟩,
        ⟨(.fn .sin), (.mul (.lit (nat_lit 2)) (.var (nat_lit 0)))⟩,
        ⟨(.fn .sin), (.var (nat_lit 0))⟩,
        ⟨(.fn .cos), (.var (nat_lit 0))⟩,
        ⟨(.fn .cos), (.add (.var (nat_lit 0)) (.var (nat_lit 0)))⟩],
        [(.sinAdd (.var (nat_lit 0)) (.var (nat_lit 0)))],
        [[([], Int.ofNat (nat_lit 1), nat_lit 1)]]⟩

-- `d/dx (x log x - x) = log x`: `x · x⁻¹ = 1`, with `x ≠ 0` derived from `0 < x`
example (x : ℝ) (hx : 0 < x) : HasDerivAt (fun y => y * Real.log y - y) (Real.log x) x := by
  alkahest_check using ⟨[⟨(.var (nat_lit 0)), .zero⟩,
        ⟨(.fn .log), (.var (nat_lit 0))⟩,
        ⟨.inv, (.var (nat_lit 0))⟩],
        [(.inv (.var (nat_lit 0)))],
        [[([], Int.ofNat (nat_lit 1), nat_lit 1)]]⟩

-- `d/dx tan x = 1 + tan² x`: `cos · cos⁻¹ = 1`, `tan = sin / cos`, `sin² + cos² = 1`
example (x : ℝ) (h : Real.cos x ≠ 0) :
    HasDerivAt (fun y => Real.tan y) (1 + Real.tan x ^ 2) x := by
  alkahest_check using ⟨[⟨(.var (nat_lit 0)), .zero⟩,
        ⟨(.fn .cos), (.var (nat_lit 0))⟩,
        ⟨.inv, (.app .cos (.var (nat_lit 0)))⟩,
        ⟨(.fn .tan), (.var (nat_lit 0))⟩,
        ⟨(.fn .sin), (.var (nat_lit 0))⟩],
        [(.inv (.app .cos (.var (nat_lit 0)))),
        (.tan (.var (nat_lit 0))),
        (.pyth (.var (nat_lit 0)))],
        [[([(nat_lit 1, nat_lit 1), (nat_lit 2, nat_lit 1)], Int.ofNat (nat_lit 1), nat_lit 1),
          ([], Int.ofNat (nat_lit 1), nat_lit 1)],
        [([(nat_lit 2, nat_lit 1), (nat_lit 4, nat_lit 1)], Int.negSucc (nat_lit 0), nat_lit 1),
          ([(nat_lit 3, nat_lit 1)], Int.negSucc (nat_lit 0), nat_lit 1)],
        [([(nat_lit 2, nat_lit 2)], Int.negSucc (nat_lit 0), nat_lit 1)]]⟩

/-! ## The trusted base: Lean's standard axioms only (no `Lean.ofReduceBool`) -/

theorem tactic_axioms (x : ℝ) (h : Real.cos x ≠ 0) :
    HasDerivAt (fun y => Real.tan y) (Real.cos x ^ 2)⁻¹ x := by
  alkahest_check

/-- info: 'tactic_axioms' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms tactic_axioms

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

-- `Ci` needs `0 < x`: `x ≠ 0` is not enough
example (x : ℝ) (hx : x ≠ 0) : True := by
  fail_if_success
    have : HasDerivAt (fun y => Alkahest.Kernel.Ci y) (Real.cos x / x) x := by alkahest_check
  trivial

-- Fresnel `S` is the normalised one
example (x : ℝ) : True := by
  fail_if_success
    have : HasDerivAt (fun y => Alkahest.Kernel.fresnelS y) (Real.sin (x ^ 2)) x := by
      alkahest_check
  trivial

-- roots `x ^ (1/q)` are not reified, so a derivative of one is refused
example (x : ℝ) (hx : 0 < x) : True := by
  fail_if_success
    have : HasDerivAt (fun y : ℝ => y ^ ((1 : ℝ) / ((3 : ℕ) : ℝ)))
        (3 * (x ^ ((1 : ℝ) / ((3 : ℕ) : ℝ))) ^ 2)⁻¹ x := by alkahest_check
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
