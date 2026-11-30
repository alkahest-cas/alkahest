/-
Special functions known to the kernel, with their derivatives.

Mathlib (v4.36) defines none of `erf`, `Si`, `Ci`, `Ei`, `li`, the Fresnel
integrals or the dilogarithm, so they are defined here, each by its textbook
integral representation. The kernel only ever needs a function's *derivative*
(its normal form treats `g u` as an opaque atom), so every definition comes
with one `HasDerivAt` lemma, proved from Mathlib's fundamental theorem of
calculus. Certificates that mention these functions state their theorems about
exactly these definitions:

| name | definition | real domain used by the kernel |
|---|---|---|
| `erf x`      | `2/√π · ∫₀ˣ exp (-t²) dt`                     | all `x` |
| `erfc x`     | `1 - erf x`                                   | all `x` |
| `erfi x`     | `2/√π · ∫₀ˣ exp (t²) dt`                      | all `x` |
| `Si x`       | `∫₀ˣ sin t / t dt` (`Real.sinc` integrand)    | all `x` |
| `Shi x`      | `∫₀ˣ sinh t / t dt`                           | all `x` |
| `Ci x`       | `γ + log x + ∫₀ˣ (cos t - 1) / t dt`          | `x > 0` |
| `Chi x`      | `γ + log x + ∫₀ˣ (cosh t - 1) / t dt`         | `x > 0` |
| `Ei x`       | `γ + log |x| + ∫₀ˣ (exp t - 1) / t dt`        | `x > 0` |
| `li x`       | `Ei (log x)`                                  | `x > 0`, `x ≠ 1` |
| `dilog x`    | `Li₂ x = -∫₀ˣ log (1 - t) / t dt`             | `x < 1` |
| `fresnelS x` | `∫₀ˣ sin (π t² / 2) dt` (normalised)          | all `x` |
| `fresnelC x` | `∫₀ˣ cos (π t² / 2) dt` (normalised)          | all `x` |

`γ` is Mathlib's `Real.eulerMascheroniConstant`; `log` is `Real.log`, which
is `log |x|` for negative `x`. The kernel's derivative rules use each function
only on the domain in the last column, and certificates state it as hypotheses. Each integrand `(g t - g 0) / t` is Mathlib's
`dslope g 0 t`, which fills the removable singularity at `t = 0` with `g' 0`
(`Real.sinc = dslope sin 0` is the same construction), so every integrand is
continuous and the integrals are ordinary interval integrals.

These are the standard functions of DLMF §7.2 (erf, erfc, Fresnel, with the
`π/2` normalisation alkahest, SymPy, SciPy and Mathematica use), §6.2 (Si, Ci,
Shi, Chi, Ei, li; DLMF 6.6.1–6.6.6 give the `γ + log` forms) and §25.12
(`Li₂`, principal branch, real on `x ≤ 1`). `Ei` and `li` are real-valued on
their whole real domain (`Ei` as the principal value for `x < 0`), which is
where the `log |x|` form agrees with them, but the kernel uses `Ei` on `x > 0`
only; `Ci` and `Chi` are complex for `x < 0`, so the kernel only uses them on
`x > 0`.

Rational powers `x ^ (1/q)` are Mathlib's `Real.rpow`; the kernel uses them
for `x > 0` only (`Real.rpow` of a negative base is not the real root).
-/
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Sinc
import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Pow.Deriv
import Mathlib.Analysis.Calculus.DSlope
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.NumberTheory.Harmonic.EulerMascheroni

namespace Alkahest.Kernel

open Real

/-- The error function `erf x = 2/√π · ∫₀ˣ exp (-t²) dt`. -/
noncomputable def erf (x : ℝ) : ℝ := 2 / √π * ∫ t in (0 : ℝ)..x, exp (-t ^ 2)

/-- The complementary error function `erfc x = 1 - erf x`. -/
noncomputable def erfc (x : ℝ) : ℝ := 1 - erf x

/-- The imaginary error function `erfi x = 2/√π · ∫₀ˣ exp (t²) dt`. -/
noncomputable def erfi (x : ℝ) : ℝ := 2 / √π * ∫ t in (0 : ℝ)..x, exp (t ^ 2)

/-- The sine integral `Si x = ∫₀ˣ sin t / t dt`, with `Real.sinc` as the integrand. -/
noncomputable def Si (x : ℝ) : ℝ := ∫ t in (0 : ℝ)..x, sinc t

/-- The hyperbolic sine integral `Shi x = ∫₀ˣ sinh t / t dt`. -/
noncomputable def Shi (x : ℝ) : ℝ := ∫ t in (0 : ℝ)..x, dslope sinh 0 t

/-- The cosine integral `Ci x = γ + log x + ∫₀ˣ (cos t - 1) / t dt` (for `x > 0`). -/
noncomputable def Ci (x : ℝ) : ℝ :=
  eulerMascheroniConstant + log x + ∫ t in (0 : ℝ)..x, dslope cos 0 t

/-- The hyperbolic cosine integral `Chi x = γ + log x + ∫₀ˣ (cosh t - 1) / t dt` (`x > 0`). -/
noncomputable def Chi (x : ℝ) : ℝ :=
  eulerMascheroniConstant + log x + ∫ t in (0 : ℝ)..x, dslope cosh 0 t

/-- The exponential integral `Ei x = γ + log |x| + ∫₀ˣ (exp t - 1) / t dt` (`x ≠ 0`). -/
noncomputable def Ei (x : ℝ) : ℝ :=
  eulerMascheroniConstant + log x + ∫ t in (0 : ℝ)..x, dslope exp 0 t

/-- The logarithmic integral `li x = Ei (log x)` (`x > 0`, `x ≠ 1`). -/
noncomputable def li (x : ℝ) : ℝ := Ei (log x)

/-- The dilogarithm `Li₂ x = -∫₀ˣ log (1 - t) / t dt` (`x ≤ 1`). -/
noncomputable def dilog (x : ℝ) : ℝ := -∫ t in (0 : ℝ)..x, dslope (fun s => log (1 - s)) 0 t

/-- The Fresnel sine integral `S x = ∫₀ˣ sin (π t² / 2) dt`. -/
noncomputable def fresnelS (x : ℝ) : ℝ := ∫ t in (0 : ℝ)..x, sin (π * t ^ 2 / 2)

/-- The Fresnel cosine integral `C x = ∫₀ˣ cos (π t² / 2) dt`. -/
noncomputable def fresnelC (x : ℝ) : ℝ := ∫ t in (0 : ℝ)..x, cos (π * t ^ 2 / 2)

/-! ### Derivatives -/

theorem hasDerivAt_integral_of_continuous {f : ℝ → ℝ} (hf : Continuous f) (x : ℝ) :
    HasDerivAt (fun u => ∫ t in (0 : ℝ)..u, f t) (f x) x :=
  (hf.integral_hasStrictDerivAt 0 x).hasDerivAt

/-- `dslope g 0` is continuous when `g` is differentiable. -/
theorem continuous_dslope_zero {g : ℝ → ℝ} (hg : Differentiable ℝ g) :
    Continuous (dslope g 0) := by
  refine continuous_iff_continuousAt.2 fun t => ?_
  by_cases ht : t = 0
  · subst ht; exact continuousAt_dslope_same.2 (hg 0)
  · exact (continuousAt_dslope_of_ne ht).2 (hg t).continuousAt

theorem dslope_zero_of_ne (g : ℝ → ℝ) {t : ℝ} (ht : t ≠ 0) :
    dslope g 0 t = (g t - g 0) / t := by
  rw [dslope_of_ne _ ht, slope_def_field, sub_zero]

theorem erf_hasDerivAt (x : ℝ) : HasDerivAt erf (2 / √π * exp (-x ^ 2)) x :=
  (hasDerivAt_integral_of_continuous (by fun_prop) x).const_mul _

theorem erfc_hasDerivAt (x : ℝ) : HasDerivAt erfc (-(2 / √π * exp (-x ^ 2))) x :=
  (erf_hasDerivAt x).const_sub 1

theorem erfi_hasDerivAt (x : ℝ) : HasDerivAt erfi (2 / √π * exp (x ^ 2)) x :=
  (hasDerivAt_integral_of_continuous (by fun_prop) x).const_mul _

theorem Si_hasDerivAt (x : ℝ) : HasDerivAt Si (sinc x) x :=
  hasDerivAt_integral_of_continuous continuous_sinc x

theorem Shi_hasDerivAt (x : ℝ) : HasDerivAt Shi (dslope sinh 0 x) x :=
  hasDerivAt_integral_of_continuous (continuous_dslope_zero differentiable_sinh) x

theorem fresnelS_hasDerivAt (x : ℝ) : HasDerivAt fresnelS (sin (π * x ^ 2 / 2)) x :=
  hasDerivAt_integral_of_continuous (by fun_prop) x

theorem fresnelC_hasDerivAt (x : ℝ) : HasDerivAt fresnelC (cos (π * x ^ 2 / 2)) x :=
  hasDerivAt_integral_of_continuous (by fun_prop) x

/-- `γ + log x + ∫₀ˣ dslope g 0` has derivative `g x / x` at `x ≠ 0` when `g 0 = 1`. -/
theorem logInt_hasDerivAt {g : ℝ → ℝ} (hg : Differentiable ℝ g) (h0 : g 0 = 1) {x : ℝ}
    (hx : x ≠ 0) :
    HasDerivAt (fun u => eulerMascheroniConstant + log u + ∫ t in (0 : ℝ)..u, dslope g 0 t)
      (g x / x) x := by
  have h := ((hasDerivAt_log hx).const_add eulerMascheroniConstant).add
    (hasDerivAt_integral_of_continuous (continuous_dslope_zero hg) x)
  refine h.congr_deriv ?_
  rw [dslope_zero_of_ne g hx, h0]
  field_simp
  ring

theorem Si_hasDerivAt_of_ne {x : ℝ} (hx : x ≠ 0) : HasDerivAt Si (sin x / x) x := by
  simpa [sinc_of_ne_zero hx] using Si_hasDerivAt x

theorem Shi_hasDerivAt_of_ne {x : ℝ} (hx : x ≠ 0) : HasDerivAt Shi (sinh x / x) x := by
  simpa [dslope_zero_of_ne _ hx] using Shi_hasDerivAt x

theorem Ci_hasDerivAt {x : ℝ} (hx : x ≠ 0) : HasDerivAt Ci (cos x / x) x :=
  logInt_hasDerivAt differentiable_cos cos_zero hx

theorem Chi_hasDerivAt {x : ℝ} (hx : x ≠ 0) : HasDerivAt Chi (cosh x / x) x :=
  logInt_hasDerivAt differentiable_cosh cosh_zero hx

theorem Ei_hasDerivAt {x : ℝ} (hx : x ≠ 0) : HasDerivAt Ei (exp x / x) x :=
  logInt_hasDerivAt differentiable_exp exp_zero hx

theorem li_hasDerivAt {x : ℝ} (hx : 0 < x) (h1 : x - 1 ≠ 0) : HasDerivAt li (log x)⁻¹ x := by
  have hl : log x ≠ 0 := log_ne_zero_of_pos_of_ne_one hx (sub_ne_zero.1 h1)
  have h := (Ei_hasDerivAt hl).comp x (hasDerivAt_log hx.ne')
  refine h.congr_deriv ?_
  rw [exp_log hx]
  field_simp

theorem dilog_hasDerivAt {x : ℝ} (h1 : x < 1) (hx : x ≠ 0) :
    HasDerivAt dilog (-(log (1 - x) / x)) x := by
  set g : ℝ → ℝ := fun s => log (1 - s)
  have hgd : ∀ s : ℝ, s < 1 → DifferentiableAt ℝ g s := fun s hs =>
    ((differentiableAt_id.const_sub 1).log (by simp; linarith))
  have hc : ContinuousOn (dslope g 0) (Set.Iio 1) := by
    intro t ht
    refine ContinuousAt.continuousWithinAt ?_
    by_cases h0 : t = 0
    · subst h0; exact continuousAt_dslope_same.2 (hgd 0 (by norm_num))
    · exact (continuousAt_dslope_of_ne h0).2 (hgd t ht).continuousAt
  have hsub : Set.uIcc 0 x ⊆ Set.Iio 1 := by
    intro t ht
    rcases Set.mem_uIcc.1 ht with ⟨_, h⟩ | ⟨_, h⟩
    · exact lt_of_le_of_lt h h1
    · exact lt_of_le_of_lt h zero_lt_one
  have hI : IntervalIntegrable (dslope g 0) MeasureTheory.volume 0 x :=
    (hc.mono hsub).intervalIntegrable
  have hm : StronglyMeasurableAtFilter (dslope g 0) (nhds x) :=
    hc.stronglyMeasurableAtFilter isOpen_Iio x h1
  have hca : ContinuousAt (dslope g 0) x := hc.continuousAt (Iio_mem_nhds h1)
  have h := (intervalIntegral.integral_hasDerivAt_right hI hm hca).neg
  refine h.congr_deriv ?_
  rw [dslope_zero_of_ne g hx]
  simp [g]

/-- `x ^ (1/q)` has derivative `(q · (x ^ (1/q)) ^ (q - 1))⁻¹` at `x > 0`. -/
theorem root_hasDerivAt (q : ℕ) {x : ℝ} (hx : 0 < x) :
    HasDerivAt (fun t : ℝ => t ^ ((1 : ℝ) / (q : ℝ)))
      (((q : ℝ) * (x ^ ((1 : ℝ) / (q : ℝ))) ^ (q - 1))⁻¹) x := by
  refine (hasDerivAt_rpow_const (Or.inl hx.ne')).congr_deriv ?_
  rcases Nat.eq_zero_or_pos q with rfl | hq
  · simp
  · have hq' : (q : ℝ) ≠ 0 := by exact_mod_cast hq.ne'
    rw [← rpow_natCast, ← rpow_mul hx.le, Nat.cast_sub hq, Nat.cast_one]
    have e : (1 : ℝ) / q - 1 = -((1 / q) * (q - 1)) := by field_simp; ring
    rw [e, rpow_neg hx.le]
    field_simp

end Alkahest.Kernel
