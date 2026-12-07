-- Smoke tests for the reflective kernel (`lake env lean test/KernelSmoke.lean`, run in CI).
import Alkahest.Kernel

open Alkahest.Kernel

-- ∫ x² sin x = -x² cos x + 2x sin x + 2 cos x
theorem t1 (x : ℝ) :
    HasDerivAt (fun (x : ℝ) => -(x ^ 2 * Real.cos x) + (2:ℝ) * x * Real.sin x + (2:ℝ) * Real.cos x)
      (x ^ 2 * Real.sin x) x :=
  integral_sound (H := []) (w := ⟨[⟨.var 0, .zero⟩, ⟨.fn .sin, .var 0⟩, ⟨.fn .cos, .var 0⟩], [], []⟩)
    (F := .add (.add (.neg (.mul (.pow (.var 0) 2) (.app .cos (.var 0))))
      (.mul (.mul (.lit 2) (.var 0)) (.app .sin (.var 0)))) (.mul (.lit 2) (.app .cos (.var 0))))
    (f := .mul (.pow (.var 0) 2) (.app .sin (.var 0)))
    (by decide +kernel) [] x trivial

-- ∫ 1/x = log x  on x ≠ 0
theorem t2 (x : ℝ) (h1 : x ≠ 0) : HasDerivAt (fun (x : ℝ) => Real.log x) (x⁻¹) x :=
  integral_sound (H := [.ne (.var 0)])
    (w := ⟨[⟨.var 0, .zero⟩, ⟨.fn .log, .var 0⟩, ⟨.inv, .var 0⟩], [], []⟩)
    (F := .app .log (.var 0)) (f := .inv (.var 0)) (by decide +kernel) [] x ⟨h1, trivial⟩

-- ∫ sin x cos x = -cos(2x)/4, through the relation `sin (x + x) = …` with cofactor 1/2
theorem t3 (x : ℝ) :
    HasDerivAt (fun (x : ℝ) => -(Real.cos ((2:ℝ) * x)) / (4:ℝ)) (Real.sin x * Real.cos x) x :=
  integral_sound (H := [])
    (w := ⟨[⟨.var 0, .zero⟩, ⟨.fn .sin, .var 0⟩, ⟨.fn .cos, .var 0⟩,
      ⟨.fn .sin, .mul (.lit 2) (.var 0)⟩, ⟨.fn .cos, .mul (.lit 2) (.var 0)⟩],
      [.sinAdd (.var 0) (.var 0)], [[([], 1, 2)]]⟩)
    (F := .div (.neg (.app .cos (.mul (.lit 2) (.var 0)))) (.lit 4))
    (f := .mul (.app .sin (.var 0)) (.app .cos (.var 0))) (by decide +kernel) [] x trivial

-- ∫ 1/(x² + 1) = atan x: `1 + x²` (from `D`) and `x² + 1` are one atom
theorem t4 (x : ℝ) : HasDerivAt (fun (x : ℝ) => Real.arctan x) ((x ^ 2 + 1)⁻¹) x :=
  integral_sound (H := [])
    (w := ⟨[⟨.var 0, .zero⟩, ⟨.inv, .add (.pow (.var 0) 2) .one⟩], [], []⟩)
    (F := .app .atan (.var 0)) (f := .inv (.add (.pow (.var 0) 2) .one)) (by decide +kernel) [] x
    trivial

-- A wrong antiderivative is rejected by the checker (d/dx sin x ≠ sin x).
example : checkIntegral [] (.app .sin (.var 0)) (.app .sin (.var 0))
    ⟨[⟨.var 0, .zero⟩, ⟨.fn .sin, .var 0⟩, ⟨.fn .cos, .var 0⟩], [], []⟩ = false := by
  decide +kernel

-- A missing domain hypothesis is rejected (log needs x ≠ 0).
example : checkIntegral [] (.app .log (.var 0)) (.inv (.var 0))
    ⟨[⟨.var 0, .zero⟩, ⟨.fn .log, .var 0⟩, ⟨.inv, .var 0⟩], [], []⟩ = false := by
  decide +kernel

-- Special functions: `Si` needs `x ≠ 0` (its rule `sin x / x` uses Lean's `t / 0 = 0`).
example : checkIntegral [] (.app .Si (.var 0)) (.div (.app .sin (.var 0)) (.var 0))
    ⟨[⟨.var 0, .zero⟩, ⟨.fn .Si, .var 0⟩, ⟨.fn .sin, .var 0⟩, ⟨.inv, .var 0⟩], [], []⟩ = false := by
  decide +kernel

-- ∫ sin x / x = Si x on x ≠ 0
theorem t5 (x : ℝ) (h1 : x ≠ 0) :
    HasDerivAt (fun (x : ℝ) => Alkahest.Kernel.Si x) (Real.sin x / x) x :=
  integral_sound (H := [.ne (.var 0)])
    (w := ⟨[⟨.var 0, .zero⟩, ⟨.fn .Si, .var 0⟩, ⟨.fn .sin, .var 0⟩, ⟨.inv, .var 0⟩], [], []⟩)
    (F := .app .Si (.var 0)) (f := .div (.app .sin (.var 0)) (.var 0)) (by decide +kernel) [] x
    ⟨h1, trivial⟩

-- `Li₂` is only used on `x < 1`: without that hypothesis the checker refuses.
example : checkIntegral [.ne (.var 0)] (.app .dilog (.var 0))
    (.neg (.div (.app .log (.sub .one (.var 0))) (.var 0)))
    ⟨[⟨.var 0, .zero⟩, ⟨.fn .dilog, .var 0⟩, ⟨.fn .log, .sub .one (.var 0)⟩, ⟨.inv, .var 0⟩],
      [], []⟩ = false := by
  decide +kernel

-- Fresnel `S` is the normalised one: `sin (x²)` is not its derivative.
example : checkIntegral [] (.app .fresnelS (.var 0)) (.app .sin (.pow (.var 0) 2))
    ⟨[⟨.var 0, .zero⟩, ⟨.fn .fresnelS, .var 0⟩, ⟨.pi, .zero⟩, ⟨.fn .sin, .pow (.var 0) 2⟩,
      ⟨.fn .sin, .div (.mul .pi (.pow (.var 0) 2)) (.lit 2)⟩], [], []⟩ = false := by
  decide +kernel

-- Cube roots: (x ^ (1/3)) ^ 3 = x is a relation; ∫ x^(1/3) = 3/4 · (x^(1/3))^4 on x > 0.
theorem t6 (x : ℝ) (h1 : 0 < x) :
    HasDerivAt (fun (x : ℝ) => (3 : ℝ) * (x ^ ((1 : ℝ) / ((3 : ℕ) : ℝ))) ^ (4 : ℕ) / (4 : ℝ))
      (x ^ ((1 : ℝ) / ((3 : ℕ) : ℝ))) x :=
  integral_sound (H := [.pos (.var 0)])
    (F := .div (.mul (.lit 3) (.pow (.app (.root 3) (.var 0)) 4)) (.lit 4))
    (f := .app (.root 3) (.var 0))
    (w := ⟨[⟨.var 0, .zero⟩, ⟨.fn (.root 3), .var 0⟩, ⟨.inv, .app (.root 3) (.var 0)⟩],
      [.inv (.app (.root 3) (.var 0))],
      [[([(1, 2), (2, 1)], 1, 1), ([(1, 1)], 1, 1)]]⟩)
    (by decide +kernel) [] x ⟨h1, trivial⟩

-- Congruence: `sin (√2² · x) = sin (2x)`. The two arguments are different atoms' arguments;
-- `congr` joins them, its argument equality `√2²·x - 2x = x · (√2² - 2)` certified by the
-- `sqrt` relation after it.
theorem t7 (x : ℝ) : Real.sin (Real.sqrt (2 : ℝ) ^ 2 * x) = Real.sin ((2 : ℝ) * x) :=
  checkEq_sound (H := [])
    (lhs := .app .sin (.mul (.pow (.app .sqrt (.lit 2)) 2) (.var 0)))
    (rhs := .app .sin (.mul (.lit 2) (.var 0)))
    (w := ⟨[⟨.var 0, .zero⟩, ⟨.fn .sqrt, .lit 2⟩,
      ⟨.fn .sin, .mul (.pow (.app .sqrt (.lit 2)) 2) (.var 0)⟩, ⟨.fn .sin, .mul (.lit 2) (.var 0)⟩],
      [.congr .sin (.mul (.pow (.app .sqrt (.lit 2)) 2) (.var 0)) (.mul (.lit 2) (.var 0))
        [[([(0, 1)], 1, 1)]],
       .sqrt (.lit 2)],
      [[([], 1, 1)], []]⟩)
    (by decide +kernel) [x] trivial

-- A congruence whose argument equality is not certified is rejected: the cofactor is wrong …
example : checkEq [] (.app .sin (.mul (.pow (.app .sqrt (.lit 2)) 2) (.var 0)))
    (.app .sin (.mul (.lit 2) (.var 0)))
    ⟨[⟨.var 0, .zero⟩, ⟨.fn .sqrt, .lit 2⟩,
      ⟨.fn .sin, .mul (.pow (.app .sqrt (.lit 2)) 2) (.var 0)⟩, ⟨.fn .sin, .mul (.lit 2) (.var 0)⟩],
      [.congr .sin (.mul (.pow (.app .sqrt (.lit 2)) 2) (.var 0)) (.mul (.lit 2) (.var 0))
        [[([(0, 1)], 1, 2)]],
       .sqrt (.lit 2)],
      [[([], 1, 1)], []]⟩ = false := by
  decide +kernel

-- … and it cannot use a relation listed before it (the certified equalities are well founded).
example : checkEq [] (.app .sin (.mul (.pow (.app .sqrt (.lit 2)) 2) (.var 0)))
    (.app .sin (.mul (.lit 2) (.var 0)))
    ⟨[⟨.var 0, .zero⟩, ⟨.fn .sqrt, .lit 2⟩,
      ⟨.fn .sin, .mul (.pow (.app .sqrt (.lit 2)) 2) (.var 0)⟩, ⟨.fn .sin, .mul (.lit 2) (.var 0)⟩],
      [.sqrt (.lit 2),
       .congr .sin (.mul (.pow (.app .sqrt (.lit 2)) 2) (.var 0)) (.mul (.lit 2) (.var 0))
        [[([(0, 1)], 1, 1)]]],
      [[], [([], 1, 1)]]⟩ = false := by
  decide +kernel

#print axioms t5
#print axioms t6
#print axioms t7

-- Definite integrals (`Alkahest.Kernel.DefInt`).

-- ∫₁² 1/x = log 2 - log 1: the interval decider proves `x ≠ 0` on [1, 2].
theorem d1 : ∫ x in (1:ℝ)..(2:ℝ), (x:ℝ)⁻¹ = Real.log (2:ℝ) - Real.log (1:ℝ) :=
  defint_sound (P := []) (X := [.ne (.var 0)])
    (F := .app .log (.var 0)) (f := .inv (.var 0)) (A := .one) (B := .lit 2)
    (w := ⟨[⟨.var 0, .zero⟩, ⟨.fn .log, .var 0⟩, ⟨.inv, .var 0⟩], [], []⟩)
    (pts := [(1, 1), (2, 1)]) (by decide +kernel) [] trivial

-- ∫₀ʸ cos x = sin y - sin 0: no condition on `x`, so a symbolic endpoint is fine.
theorem d2 (y : ℝ) : ∫ x in (0:ℝ)..(y:ℝ), Real.cos (x:ℝ) = Real.sin (y:ℝ) - Real.sin (0:ℝ) :=
  defint_sound (P := []) (X := [])
    (F := .app .sin (.var 0)) (f := .app .cos (.var 0)) (A := .zero) (B := .var 1)
    (w := ⟨[⟨.var 0, .zero⟩, ⟨.fn .sin, .var 0⟩, ⟨.fn .cos, .var 0⟩], [], []⟩)
    (pts := []) (by decide +kernel) [y] trivial

-- An interior pole is rejected: `x ≠ 0` cannot be proved on [-1, 1] …
example : checkDefInt [] [.ne (.var 0)] (.app .log (.var 0)) (.inv (.var 0)) (.neg .one) .one
    ⟨[⟨.var 0, .zero⟩, ⟨.fn .log, .var 0⟩, ⟨.inv, .var 0⟩], [], []⟩ [(-1, 1), (1, 1)] = false := by
  decide +kernel

-- … and so is a subdivision that does not cover the endpoints.
example : checkDefInt [] [.ne (.var 0)] (.app .log (.var 0)) (.inv (.var 0)) .one (.lit 3)
    ⟨[⟨.var 0, .zero⟩, ⟨.fn .log, .var 0⟩, ⟨.inv, .var 0⟩], [], []⟩ [(1, 1), (2, 1)] = false := by
  decide +kernel

-- `tan x` on [0, π/4]: `cos x ≠ 0` from `1 - 2x/π ≤ cos x`.
example : condOn 0 (785398 / 1000000) (.ne (.app .cos (.var 0))) = true := by decide +kernel
-- `sin x` on [1, 3]: positive (Jordan's inequality on [1, π/2], `sin (π - t)` beyond).
example : piecesOk [] [.pos (.app .sin (.var 0))] 1 [(3, 2), (2, 1), (3, 1)] = true := by
  decide +kernel

-- Special functions on nonnegative intervals: `erf` from its integral, roots between `min t 1` and `max t 1`.
example : condOn (1 / 2) 2 (.pos (.app .erf (.var 0))) = true := by decide +kernel
example : condOn 1 4 (.pos (.sub (.app (.root 2) (.var 0)) (.div .one (.lit 2)))) = true := by
  decide +kernel
-- … and no enclosure on an interval reaching below 0.
example : condOn (-1) 1 (.ne (.app .erf (.var 0))) = false := by decide +kernel

-- `sinh`, `cosh`, `arsinh` have enclosures; `sin` is reduced by whole turns before enclosing.
example : condOn 1 2 (.pos (.app .sinh (.var 0))) = true := by decide +kernel
example : condOn (-1) 1 (.pos (.sub (.app .cosh (.var 0)) (.div .one (.lit 2)))) = true := by
  decide +kernel
example : condOn (1 / 2) 3 (.pos (.app .arsinh (.var 0))) = true := by decide +kernel
example : condOn 7 8 (.pos (.app .sin (.var 0))) = true := by decide +kernel

-- A parameter in a condition: `x + a ≠ 0` on `[0, 1]` from `a > 0` (the sign checker on the piece).
example : piecesOk [.pos (.var 1)] [.ne (.add (.var 0) (.var 1))] 0 [(1, 1)] = true := by
  decide +kernel

-- ∫₀¹ log x = (1·log 1 - 1) - (0·log 0 - 0): `log` is singular at 0, but `x log x - x` is
-- continuous there, `log x ≠ 0`… is only needed on (0, 1), and `log x ≤ 0` makes it integrable.
theorem d3 : ∫ x in (0:ℝ)..(1:ℝ), Real.log x =
    ((1:ℝ) * Real.log (1:ℝ) - (1:ℝ)) - ((0:ℝ) * Real.log (0:ℝ) - (0:ℝ)) :=
  defint_open_sound (P := []) (X := [.ne (.var 0)])
    (F := .sub (.mul (.var 0) (.app .log (.var 0))) (.var 0)) (f := .app .log (.var 0))
    (A := .zero) (B := .one)
    (w := ⟨[⟨.var 0, .zero⟩, ⟨.fn .log, .var 0⟩, ⟨.inv, .var 0⟩], [.inv (.var 0)], [[([], 1, 1)]]⟩)
    (pts := [(0, 1), (1, 1)]) (pos := false) (by decide +kernel) [] trivial

-- … the same claim with the wrong sign for integrability is rejected.
example : checkDefIntOpen [] [.ne (.var 0)] (.sub (.mul (.var 0) (.app .log (.var 0))) (.var 0))
    (.app .log (.var 0)) .zero .one
    ⟨[⟨.var 0, .zero⟩, ⟨.fn .log, .var 0⟩, ⟨.inv, .var 0⟩], [.inv (.var 0)], [[([], 1, 1)]]⟩
    [(0, 1), (1, 1)] true = false := by
  decide +kernel

-- ∫₁^∞ 1/x² = 0 - (-1/1): `-x⁻¹ → 0` at `+∞` (the limit rules), and `1/x² ≥ 0`.
theorem d4 : ∫ x in Set.Ioi (1:ℝ), ((x:ℝ) ^ 2)⁻¹ = (0:ℝ) - -((1:ℝ))⁻¹ :=
  defint_top_sound (P := []) (X := [.ne (.var 0)]) (F := .neg (.inv (.var 0)))
    (f := .inv (.pow (.var 0) 2)) (A := .one) (L := .zero)
    (w := ⟨[⟨.var 0, .zero⟩, ⟨.inv, .var 0⟩], [], []⟩) (wl := ⟨[], [], []⟩) (pos := true)
    (by decide +kernel) [] trivial

-- … and `1/x` (no finite limit of `log x`) is not certified as improperly integrable.
example : checkDefIntTop [] [.ne (.var 0)] (.app .log (.var 0)) (.inv (.var 0)) .one .zero
    ⟨[⟨.var 0, .zero⟩, ⟨.fn .log, .var 0⟩, ⟨.inv, .var 0⟩], [], []⟩ ⟨[], [], []⟩ true = false := by
  decide +kernel

#print axioms d3
#print axioms d4
