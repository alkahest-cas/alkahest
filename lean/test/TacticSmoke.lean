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

/-! ## Rational powers, `∀` goals and named functions -/

-- `x ^ (1/3 : ℝ)` is the kernel's root (`Real.rpow`, for `x > 0`)
example (x : ℝ) (hx : 0 < x) :
    HasDerivAt (fun y => y ^ ((1 : ℝ) / 3)) (((3 : ℝ) * (x ^ ((1 : ℝ) / 3)) ^ 2)⁻¹) x := by
  alkahest_check

-- binders and hypotheses of a `∀` goal are introduced first
example : ∀ x : ℝ, 0 < x → HasDerivAt (fun y => Real.log y) x⁻¹ x := by
  alkahest_check

/-- A function defined in this file: `alkahest_check` unfolds it. -/
noncomputable def alkahestTestF (x : ℝ) : ℝ := x ^ 2 * Real.sin x

example (x : ℝ) :
    HasDerivAt alkahestTestF (2 * x * Real.sin x + x ^ 2 * Real.cos x) x := by
  alkahest_check

example (x : ℝ) : alkahestTestF x = Real.sin x * x ^ 2 := by
  alkahest_check

/-! ## Recursive definitions: unfolded only at literal arguments, within a budget -/

/-- A structurally recursive definition of this file: `x ^ n` as a product. -/
noncomputable def alkahestTestPow : ℕ → ℝ → ℝ
  | 0, _ => 1
  | n + 1, x => x * alkahestTestPow n x

-- unfolded at a literal argument (four unfoldings)
example (x : ℝ) : alkahestTestPow 3 x = x ^ 3 := by
  alkahest_check

example (x : ℝ) : HasDerivAt (fun y => alkahestTestPow 3 y) (3 * x ^ 2) x := by
  alkahest_check

-- at a symbolic argument one step reduces (`n + 1`); `alkahestTestPow n x` stays an atom
example (n : ℕ) (x : ℝ) : alkahestTestPow (n + 1) x = x * alkahestTestPow n x := by
  alkahest_check

-- a near miss: unfolded, then rejected by the checker
example (x : ℝ) : True := by
  fail_if_success have : alkahestTestPow 3 x = x ^ 4 := by alkahest_check
  trivial

-- the budget is per goal and settable
set_option alkahest.maxUnfold 3 in
example (x : ℝ) : True := by
  fail_if_success have : alkahestTestPow 3 x = x ^ 3 := by alkahest_check
  trivial

/-- Unfolding doubles at every level: `2 ^ n` unfoldings for `alkahestTestDouble n x`. -/
noncomputable def alkahestTestDouble : ℕ → ℝ → ℝ
  | 0, x => x
  | n + 1, x => alkahestTestDouble n x + alkahestTestDouble n x

-- within the budget (`2⁷ - 1 + 2⁷ = 255` unfoldings)
example (x : ℝ) : alkahestTestDouble 7 x = 128 * x := by
  alkahest_check

-- an exponential unfolding is refused with a stable code, not unfolded until a timeout
/--
error: alkahest_check [E-LEAN-001]: unfolding `alkahestTestDouble` would exceed 256 unfoldings
-/
#guard_msgs (substring := true) in
example (x : ℝ) : alkahestTestDouble 30 x = 1073741824 * x := by
  alkahest_check

-- so is a deep recursion at a large literal argument
/--
error: alkahest_check [E-LEAN-001]: unfolding `alkahestTestPow` would exceed 256 unfoldings
-/
#guard_msgs (substring := true) in
example (x : ℝ) : alkahestTestPow 3000 x = x * alkahestTestPow 2999 x := by
  alkahest_check
