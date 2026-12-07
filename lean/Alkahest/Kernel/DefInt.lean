/-
Definite integrals: `checkDefInt` and `defint_sound`.

`checkDefInt P X F f A B w pts` accepts when

* `checkIntegral (P ++ X) F f w` accepts (so `F' = f` wherever `P ++ X` hold),
* `f` is itself differentiable — hence continuous — wherever `P ++ X` hold
  (`condsOk (P ++ X) (dconds f)`),
* the endpoints `A`, `B` and the conditions in `P` do not mention the
  integration variable `var 0` (`P` are hypotheses on the parameters), and
* every condition in `X` holds at **every** point of the interval between `A`
  and `B`: rational interval enclosures of `A` and `B` are computed, the
  witness `pts` subdivides an interval containing both, and on each piece every
  condition is decided by a rational interval enclosure of its expression
  (`encl`). `X = []` needs no interval at all, so symbolic endpoints work then.

`defint_sound` turns acceptance into
`∫ x in A..B, f x = F B - F A` with Mathlib's second fundamental theorem of
calculus for interval integrals (`intervalIntegral.integral_eq_sub_of_hasDerivAt`):
the derivative hypothesis is `integral_sound` at each point of `Set.uIcc A B`,
and interval integrability follows from the continuity of `f` there.

Everything the checker computes is `ℚ` arithmetic on literals, so it is
evaluated by `decide +kernel` like the other checkers.
-/
import Alkahest.Kernel.Check
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Analysis.Real.Pi.Bounds
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Arctan
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Inverse
import Mathlib.Analysis.SpecialFunctions.Log.NegMulLog
import Mathlib.MeasureTheory.Integral.IntegralEqImproper
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.Real.Sqrt

namespace Alkahest.Kernel

/-! ### Expressions that do not mention the integration variable -/

/-- `var 0` does not occur in the expression. -/
def AExpr.freeOf0 : AExpr → Bool
  | .var i => i != 0
  | .zero => true
  | .one => true
  | .lit _ => true
  | .pi => true
  | .add a b => a.freeOf0 && b.freeOf0
  | .sub a b => a.freeOf0 && b.freeOf0
  | .mul a b => a.freeOf0 && b.freeOf0
  | .div a b => a.freeOf0 && b.freeOf0
  | .neg a => a.freeOf0
  | .inv a => a.freeOf0
  | .pow a _ => a.freeOf0
  | .app _ a => a.freeOf0

theorem AExpr.eval_freeOf0 (ps : List ℝ) (x y : ℝ) :
    ∀ e : AExpr, e.freeOf0 = true → e.eval (x :: ps) = e.eval (y :: ps)
  | .var i, h => by
    cases i with
    | zero => simp [freeOf0] at h
    | succ j => simp [eval]
  | .zero, _ => rfl
  | .one, _ => rfl
  | .lit _, _ => rfl
  | .pi, _ => rfl
  | .add a b, h => by
    simp only [freeOf0, Bool.and_eq_true] at h
    simp only [eval, eval_freeOf0 ps x y a h.1, eval_freeOf0 ps x y b h.2]
  | .sub a b, h => by
    simp only [freeOf0, Bool.and_eq_true] at h
    simp only [eval, eval_freeOf0 ps x y a h.1, eval_freeOf0 ps x y b h.2]
  | .mul a b, h => by
    simp only [freeOf0, Bool.and_eq_true] at h
    simp only [eval, eval_freeOf0 ps x y a h.1, eval_freeOf0 ps x y b h.2]
  | .div a b, h => by
    simp only [freeOf0, Bool.and_eq_true] at h
    simp only [eval, eval_freeOf0 ps x y a h.1, eval_freeOf0 ps x y b h.2]
  | .neg a, h => by simp only [eval, eval_freeOf0 ps x y a h]
  | .inv a, h => by simp only [eval, eval_freeOf0 ps x y a h]
  | .pow a _, h => by simp only [eval, eval_freeOf0 ps x y a h]
  | .app _ a, h => by simp only [eval, eval_freeOf0 ps x y a h]

/-- `var 0` does not occur in the condition. -/
def Cond.freeOf0 : Cond → Bool
  | .ne e => e.freeOf0
  | .pos e => e.freeOf0
  | .nonneg e => e.freeOf0
  | .lt a b => a.freeOf0 && b.freeOf0

theorem Cond.holds_freeOf0 (ps : List ℝ) (x y : ℝ) (c : Cond) (h : c.freeOf0 = true)
    (hc : c.holds (y :: ps)) : c.holds (x :: ps) := by
  cases c with
  | ne e => simpa [holds, AExpr.eval_freeOf0 ps x y e h] using hc
  | pos e => simpa [holds, AExpr.eval_freeOf0 ps x y e h] using hc
  | nonneg e => simpa [holds, AExpr.eval_freeOf0 ps x y e h] using hc
  | lt a b =>
    simp only [freeOf0, Bool.and_eq_true] at h
    simpa [holds, AExpr.eval_freeOf0 ps x y a h.1, AExpr.eval_freeOf0 ps x y b h.2] using hc

theorem HoldsAll.of_forall {ρ : List ℝ} : ∀ {cs : List Cond}, (∀ c ∈ cs, c.holds ρ) → HoldsAll ρ cs
  | [], _ => trivial
  | c :: cs, h => ⟨h c List.mem_cons_self, HoldsAll.of_forall fun d hd => h d (by simp [hd])⟩

/-! ### Rational interval enclosures -/

/-- A closed rational interval `[lo, hi]`. -/
abbrev Ival := ℚ × ℚ

/-- `t` lies in the interval. -/
def Ival.Mem (I : Ival) (t : ℝ) : Prop := (I.1 : ℝ) ≤ t ∧ t ≤ (I.2 : ℝ)

/-- Interval product. -/
def Ival.mul (I J : Ival) : Ival :=
  (min (min (I.1 * J.1) (I.1 * J.2)) (min (I.2 * J.1) (I.2 * J.2)),
   max (max (I.1 * J.1) (I.1 * J.2)) (max (I.2 * J.1) (I.2 * J.2)))

/-- Interval reciprocal, for an interval not containing `0`. -/
def Ival.inv (I : Ival) : Option Ival :=
  if 0 < I.1 || I.2 < 0 then some (I.2⁻¹, I.1⁻¹) else none

/-- Interval square. -/
def Ival.sq (I : Ival) : Ival :=
  if 0 ≤ I.1 then (I.1 * I.1, I.2 * I.2)
  else if I.2 ≤ 0 then (I.2 * I.2, I.1 * I.1)
  else (0, max (I.1 * I.1) (I.2 * I.2))

/-- Interval power `Iⁿ` (exact on even powers: `x²ᵏ = (x²)ᵏ`). -/
def Ival.pow (I : Ival) (n : Nat) : Ival :=
  if n % 2 = 0 then ((I.sq).1 ^ (n / 2), (I.sq).2 ^ (n / 2)) else (I.1 ^ n, I.2 ^ n)

/-- The number of halvings `n` used to bound `exp t` by `(1 + t/n)ⁿ ≤ exp t ≤ (1 - t/n)⁻ⁿ`:
`|t| / n < 1/2`. -/
def expN (t : ℚ) : Nat := 2 * (t.num.natAbs / t.den) + 2

/-- A lower bound for `exp t`. -/
def expLo (t : ℚ) : ℚ :=
  let s := t / expN t
  if 0 ≤ 1 + s then (1 + s) ^ expN t else 0

/-- An upper bound for `exp t` (`none` never happens for the chosen `expN`). -/
def expHi (t : ℚ) : Option ℚ :=
  let s := t / expN t
  if s < 1 then some ((1 - s)⁻¹ ^ expN t) else none

/-- `π ∈ [3.141592, 3.141593]`. -/
def piEncl : Ival := (3141592 / 1000000, 3141593 / 1000000)

/-- `sin` on `[l, u]`: `|sin| ≤ 1`, `sin t ≤ t` (`t ≥ 0`), `t ≤ sin t` (`t ≤ 0`), Jordan's
inequality `2t/π ≤ sin t` on `[0, π/2]`, `sin t = sin (π - t)` on `[π/2, π]`, and
`sin t = cos (t - π/2) ≥ 1 - (t - π/2)²/2` around `π/2`; mirrored for negative arguments. -/
def sinEncl (I : Ival) : Ival :=
  let pl := piEncl.1
  let ph := piEncl.2
  (max (max (-1) (1 - (Ival.sq (I.1 - ph / 2, I.2 - pl / 2)).2 / 2))
      (max (if I.2 ≤ 0 then I.1 else -1)
        (max (if 0 ≤ I.1 ∧ I.2 ≤ pl / 2 then 2 * I.1 / ph else -1)
          (if ph / 2 ≤ I.1 ∧ I.2 ≤ pl then 2 - 2 * I.2 / pl else -1))),
   min (min 1 (-1 + (Ival.sq (I.1 + pl / 2, I.2 + ph / 2)).2 / 2))
      (min (if 0 ≤ I.1 then I.2 else 1)
        (min (if -(pl / 2) ≤ I.1 ∧ I.2 ≤ 0 then 2 * I.2 / ph else 1)
          (if -pl ≤ I.1 ∧ I.2 ≤ -(ph / 2) then -2 - 2 * I.1 / pl else 1))))

/-- `cos` on `[l, u]`: `|cos| ≤ 1`, `1 - t²/2 ≤ cos t` (and `cos t ≤ -1 + (t - π)²/2`),
`cos t ≤ 1 - 2t²/π²` on `[-π, π]`,
`1 - 2|t|/π ≤ cos t` on `[-π/2, π/2]`, and `cos t = -cos (π - t)` on `[π/2, π]`
(mirrored). -/
def cosEncl (I : Ival) : Ival :=
  let pl := piEncl.1
  let ph := piEncl.2
  (max (-1) (max (1 - I.sq.2 / 2)
      (max (if 0 ≤ I.1 ∧ I.2 ≤ pl / 2 then 1 - 2 * I.2 / pl else -1)
        (if -(pl / 2) ≤ I.1 ∧ I.2 ≤ 0 then 1 + 2 * I.1 / pl else -1))),
   min (min (min 1 (-1 + (Ival.sq (I.1 - ph, I.2 - pl)).2 / 2))
        (if -pl ≤ I.1 ∧ I.2 ≤ pl then 1 - 2 * I.sq.1 / (ph * ph) else 1))
      (min (if ph / 2 ≤ I.1 ∧ I.2 ≤ pl then 1 - 2 * I.1 / ph else 1)
        (if -pl ≤ I.1 ∧ I.2 ≤ -(ph / 2) then 1 + 2 * I.2 / ph else 1)))

/-- `√π ∈ [1.7724, 1.7725]`. -/
def sqrtPiLo : ℚ := 17724 / 10000

def sqrtPiHi : ℚ := 17725 / 10000

/-- `t ^ (1/q)` on `[l, u] ⊆ [0, ∞)`: between `min t 1` and `max t 1`. -/
def rootEncl (I : Ival) : Ival := (if 1 ≤ I.1 then 1 else I.1, if I.2 ≤ 1 then 1 else I.2)

/-- One Newton step for `√t` from `c`; an upper bound for every `c > 0` (AM–GM). -/
def newton (t c : ℚ) : ℚ := (t / c + c) / 2

/-- An upper bound for `√t` (`0 ≤ t`): three Newton steps from `(t + 1) / 2`. -/
def sqrtUp (t : ℚ) : ℚ := newton t (newton t (newton t ((t + 1) / 2)))

/-- The number of turns `k` (from the midpoint) by which an argument interval is shifted
toward `0` before `sin`/`cos` are enclosed. Any `k` is sound; this one keeps `|t - 2kπ| ≲ π`. -/
def turns (I : Ival) : Int :=
  let q : ℚ := (I.1 + I.2) / (4 * piEncl.1) + 1 / 2
  q.num / (q.den : Int)

/-- An interval containing `I - 2kπ` (with `π` enclosed by `piEncl`). -/
def Ival.shift (I : Ival) (k : Int) : Ival :=
  if 0 ≤ k then (I.1 - 2 * k * piEncl.2, I.2 - 2 * k * piEncl.1)
  else (I.1 - 2 * k * piEncl.1, I.2 - 2 * k * piEncl.2)

/-- `arsinh` on `[l, u]` (it is increasing): `v / (1 + v) ≤ arsinh v ≤ 2v` for `v ≥ 0`, and the
mirrored bounds for `v ≤ 0`. -/
def arsinhEncl (I : Ival) : Ival :=
  (if 0 ≤ I.1 then I.1 / (1 + I.1) else 2 * I.1, if I.2 ≤ 0 then I.2 / (1 - I.2) else 2 * I.2)

/-- `cosh` on `[l, u]`: at most the larger endpoint value (`cosh` grows with `|t|`); at least
the endpoint value nearer `0` when `0 ∉ [l, u]`, else `1`. -/
def coshEncl (I : Ival) : Option Ival :=
  match expHi I.1, expHi (-I.1), expHi I.2, expHi (-I.2) with
  | some a, some b, some c, some d =>
    some (if 0 ≤ I.1 then (expLo I.1 + expLo (-I.1)) / 2
      else if I.2 ≤ 0 then (expLo I.2 + expLo (-I.2)) / 2 else 1,
      max ((a + b) / 2) ((c + d) / 2))
  | _, _, _, _ => none

/-- Enclosure of a unary function's values over an enclosure of its argument. -/
def fnEncl : Fn → Ival → Option Ival
  | .exp, I => (expHi I.2).map fun h => (expLo I.1, h)
  | .log, I =>
    if 0 < I.1 then some (1 - I.1⁻¹, I.2 - 1)
    else if I.2 < 0 then some (1 + I.2⁻¹, -I.1 - 1)
    else none
  | .logabs, I =>
    if 0 < I.1 then some (1 - I.1⁻¹, I.2 - 1)
    else if I.2 < 0 then some (1 + I.2⁻¹, -I.1 - 1)
    else none
  | .sqrt, I =>
    some (if 0 < I.1 then I.1 / sqrtUp I.1 else 0, if 0 ≤ I.2 then sqrtUp I.2 else 0)
  | .sin, I => some (sinEncl (I.shift (turns I)))
  | .cos, I => some (cosEncl (I.shift (turns I)))
  | .tan, I => (cosEncl (I.shift (turns I))).inv.map (sinEncl (I.shift (turns I))).mul
  | .tanh, _ => some (-1, 1)
  | .sinh, I =>
    match expHi I.2, expHi (-I.1) with
    | some h, some k => some ((expLo I.1 - k) / 2, (h - expLo (-I.2)) / 2)
    | _, _ => none
  | .cosh, I => coshEncl I
  | .arsinh, I => some (arsinhEncl I)
  | .atan, _ => some (-2, 2)
  | .asin, _ => some (-2, 2)
  | .acos, _ => some (0, 4)
  -- Special functions on `[l, u] ⊆ [0, ∞)`, from their defining integrals and
  -- monotonicity; any other interval (and `Si`, `Ci`, `Ei`, …) has no enclosure.
  | .erf, I =>
    if 0 ≤ I.1 then some (2 * I.1 * expLo (-(I.1 * I.1)) / sqrtPiHi, 2 * I.2 / sqrtPiLo)
    else none
  | .erfc, I =>
    if 0 ≤ I.1 then some (1 - 2 * I.2 / sqrtPiLo, 1 - 2 * I.1 * expLo (-(I.1 * I.1)) / sqrtPiHi)
    else none
  | .erfi, I =>
    if 0 ≤ I.1 then (expHi (I.2 * I.2)).map fun h => (2 * I.1 / sqrtPiHi, 2 * I.2 * h / sqrtPiLo)
    else none
  | .root _, I => if 0 ≤ I.1 then some (rootEncl I) else none
  | _, _ => none

/-- A rational enclosure of `e.eval (x :: ps)` for all `x ∈ [lo, hi]`; `none` when
the expression mentions a parameter or leaves the supported fragment. -/
def encl (lo hi : ℚ) : AExpr → Option Ival
  | .var i => if i = 0 then some (lo, hi) else none
  | .zero => some (0, 0)
  | .one => some (1, 1)
  | .lit n => some (n, n)
  | .pi => some piEncl
  | .add a b =>
    match encl lo hi a, encl lo hi b with
    | some I, some J => some (I.1 + J.1, I.2 + J.2)
    | _, _ => none
  | .sub a b =>
    match encl lo hi a, encl lo hi b with
    | some I, some J => some (I.1 - J.2, I.2 - J.1)
    | _, _ => none
  | .mul a b =>
    match encl lo hi a, encl lo hi b with
    | some I, some J => some (I.mul J)
    | _, _ => none
  | .div a b =>
    match encl lo hi a, encl lo hi b with
    | some I, some J => (J.inv).map I.mul
    | _, _ => none
  | .neg a => (encl lo hi a).map fun I => (-I.2, -I.1)
  | .inv a => (encl lo hi a).bind Ival.inv
  | .pow a n => (encl lo hi a).map fun I => I.pow n
  | .app f a => (encl lo hi a).bind (fnEncl f)

/-! #### Soundness of the enclosures -/

theorem lin_mem (c p q t : ℝ) (hp : p ≤ t) (hq : t ≤ q) :
    min (c * p) (c * q) ≤ c * t ∧ c * t ≤ max (c * p) (c * q) := by
  rcases le_total 0 c with h | h
  · exact ⟨min_le_of_left_le (mul_le_mul_of_nonneg_left hp h),
      le_max_of_le_right (mul_le_mul_of_nonneg_left hq h)⟩
  · exact ⟨min_le_of_right_le (mul_le_mul_of_nonpos_left hq h),
      le_max_of_le_left (mul_le_mul_of_nonpos_left hp h)⟩

theorem Ival.mem_mul {I J : Ival} {s t : ℝ} (hs : I.Mem s) (ht : J.Mem t) :
    (I.mul J).Mem (s * t) := by
  obtain ⟨hs1, hs2⟩ := hs
  obtain ⟨ht1, ht2⟩ := ht
  have a := lin_mem t _ _ s hs1 hs2
  have b := lin_mem (I.1 : ℝ) _ _ t ht1 ht2
  have c := lin_mem (I.2 : ℝ) _ _ t ht1 ht2
  simp only [Ival.Mem, Ival.mul, Rat.cast_min, Rat.cast_max, Rat.cast_mul]
  constructor
  · simp only [min_le_iff] at a b c ⊢
    rw [mul_comm s t]
    rcases a.1 with h | h
    · rcases b.1 with h' | h'
      · left; left; linarith [mul_comm t (I.1 : ℝ)]
      · left; right; linarith [mul_comm t (I.1 : ℝ)]
    · rcases c.1 with h' | h'
      · right; left; linarith [mul_comm t (I.2 : ℝ)]
      · right; right; linarith [mul_comm t (I.2 : ℝ)]
  · simp only [le_max_iff] at a b c ⊢
    rw [mul_comm s t]
    rcases a.2 with h | h
    · rcases b.2 with h' | h'
      · left; left; linarith [mul_comm t (I.1 : ℝ)]
      · left; right; linarith [mul_comm t (I.1 : ℝ)]
    · rcases c.2 with h' | h'
      · right; left; linarith [mul_comm t (I.2 : ℝ)]
      · right; right; linarith [mul_comm t (I.2 : ℝ)]

theorem Ival.mem_inv {I J : Ival} {t : ℝ} (h : I.inv = some J) (ht : I.Mem t) :
    J.Mem t⁻¹ := by
  unfold Ival.inv at h
  split at h
  · rename_i hc
    simp only [Option.some.injEq] at h
    subst h
    obtain ⟨h1, h2⟩ := ht
    simp only [Bool.or_eq_true, decide_eq_true_eq] at hc
    simp only [Ival.Mem, Rat.cast_inv]
    rcases hc with hc | hc
    · have hc' : (0 : ℝ) < I.1 := by exact_mod_cast hc
      have ht0 : 0 < t := lt_of_lt_of_le hc' h1
      exact ⟨inv_anti₀ ht0 h2, inv_anti₀ hc' h1⟩
    · have hc' : (I.2 : ℝ) < 0 := by exact_mod_cast hc
      have ht0 : t < 0 := lt_of_le_of_lt h2 hc'
      exact ⟨(inv_le_inv_of_neg hc' ht0).2 h2, (inv_le_inv_of_neg ht0 (by linarith)).2 h1⟩
  · simp at h

theorem Ival.mem_sq {I : Ival} {t : ℝ} (ht : I.Mem t) : I.sq.Mem (t ^ 2) := by
  obtain ⟨h1, h2⟩ := ht
  unfold Ival.sq
  split_ifs with ha hb
  · have ha' : (0 : ℝ) ≤ I.1 := by exact_mod_cast ha
    simp only [Ival.Mem, Rat.cast_mul]
    constructor <;> nlinarith
  · have hb' : (I.2 : ℝ) ≤ 0 := by exact_mod_cast hb
    simp only [Ival.Mem, Rat.cast_mul]
    constructor <;> nlinarith
  · simp only [Ival.Mem, Rat.cast_max, Rat.cast_mul, Rat.cast_zero, le_max_iff]
    refine ⟨sq_nonneg t, ?_⟩
    rcases le_total 0 t with h | h
    · right; nlinarith
    · left; nlinarith

theorem Ival.mem_pow {I : Ival} {t : ℝ} (n : Nat) (ht : I.Mem t) : (I.pow n).Mem (t ^ n) := by
  unfold Ival.pow
  split_ifs with hn
  · obtain ⟨k, rfl⟩ : ∃ k, n = 2 * k := ⟨n / 2, by omega⟩
    have hk : 2 * k / 2 = k := by omega
    rw [hk, pow_mul]
    obtain ⟨h1, h2⟩ := Ival.mem_sq ht
    have h0 : (0 : ℝ) ≤ (I.sq.1 : ℝ) := by
      unfold Ival.sq
      split_ifs
      · push_cast; nlinarith [sq_nonneg (I.1 : ℝ)]
      · push_cast; nlinarith [sq_nonneg (I.2 : ℝ)]
      · simp
    simp only [Ival.Mem, Rat.cast_pow]
    exact ⟨pow_le_pow_left₀ h0 h1 k, pow_le_pow_left₀ (h0.trans h1) h2 k⟩
  · have hodd : Odd n := Nat.odd_iff.2 (by omega)
    obtain ⟨h1, h2⟩ := ht
    simp only [Ival.Mem, Rat.cast_pow]
    exact ⟨hodd.pow_le_pow.2 h1, hodd.pow_le_pow.2 h2⟩

theorem exp_le_inv_one_sub (s : ℝ) (hs : s < 1) : Real.exp s ≤ (1 - s)⁻¹ := by
  have h1 : 1 - s ≤ Real.exp (-s) := by linarith [Real.add_one_le_exp (-s)]
  have h2 : 0 < 1 - s := by linarith
  rw [Real.exp_neg] at h1
  have := (le_inv_comm₀ h2 (Real.exp_pos s)).1 h1
  exact this

theorem expLo_le (t : ℚ) : (expLo t : ℝ) ≤ Real.exp t := by
  unfold expLo
  simp only
  split_ifs with h
  · set n := expN t
    have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (by simp only [n, expN]; omega)
    have hs : (0 : ℝ) ≤ 1 + ((t / n : ℚ) : ℝ) := by exact_mod_cast h
    have key : Real.exp t = Real.exp ((t / n : ℚ) : ℝ) ^ n := by
      rw [← Real.exp_nat_mul]; congr 1; push_cast; field_simp
    rw [key]; push_cast
    push_cast at hs
    exact pow_le_pow_left₀ hs (by linarith [Real.add_one_le_exp ((t : ℝ) / n)]) n
  · simp [(Real.exp_pos _).le]

theorem le_expHi {t h : ℚ} (e : expHi t = some h) : Real.exp t ≤ (h : ℝ) := by
  unfold expHi at e
  simp only at e
  split_ifs at e with hs
  · simp only [Option.some.injEq] at e
    subst e
    set n := expN t
    have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (by simp only [n, expN]; omega)
    have hs' : ((t / n : ℚ) : ℝ) < 1 := by exact_mod_cast hs
    have key : Real.exp t = Real.exp ((t / n : ℚ) : ℝ) ^ n := by
      rw [← Real.exp_nat_mul]; congr 1; push_cast; field_simp
    rw [key]; push_cast
    push_cast at hs'
    exact pow_le_pow_left₀ (Real.exp_pos _).le (exp_le_inv_one_sub _ hs') n

theorem log_mem_pos {l u : ℚ} {t : ℝ} (hl : 0 < l) (h1 : (l : ℝ) ≤ t) (h2 : t ≤ u) :
    ((1 - l⁻¹ : ℚ) : ℝ) ≤ Real.log t ∧ Real.log t ≤ ((u - 1 : ℚ) : ℝ) := by
  have hl' : (0 : ℝ) < l := by exact_mod_cast hl
  have ht : 0 < t := lt_of_lt_of_le hl' h1
  push_cast
  constructor
  · calc 1 - (l : ℝ)⁻¹ ≤ Real.log l := Real.one_sub_inv_le_log_of_pos hl'
      _ ≤ Real.log t := Real.log_le_log hl' h1
  · calc Real.log t ≤ Real.log u := Real.log_le_log ht h2
      _ ≤ u - 1 := Real.log_le_sub_one_of_pos (lt_of_lt_of_le ht h2)

theorem log_mem_neg {l u : ℚ} {t : ℝ} (hu : u < 0) (h1 : (l : ℝ) ≤ t) (h2 : t ≤ u) :
    ((1 + u⁻¹ : ℚ) : ℝ) ≤ Real.log t ∧ Real.log t ≤ ((-l - 1 : ℚ) : ℝ) := by
  have hu' : (0 : ℚ) < -u := by linarith
  have := log_mem_pos (l := -u) (u := -l) (t := -t) hu' (by push_cast; linarith)
    (by push_cast; linarith)
  rw [Real.log_neg_eq_log] at this
  have e : (1 - (-u)⁻¹ : ℚ) = 1 + u⁻¹ := by rw [inv_neg]; ring
  rw [e] at this
  exact this

theorem newton_spec {t c : ℚ} (ht : 0 ≤ t) (hc : 0 < c) :
    0 < newton t c ∧ Real.sqrt t ≤ (newton t c : ℝ) := by
  have ht' : (0 : ℝ) ≤ t := by exact_mod_cast ht
  have hc' : (0 : ℝ) < c := by exact_mod_cast hc
  refine ⟨by unfold newton; positivity, ?_⟩
  unfold newton
  push_cast
  have hsq := Real.sq_sqrt ht'
  rw [le_div_iff₀ (by norm_num : (0 : ℝ) < 2), div_add' _ _ _ hc'.ne', le_div_iff₀ hc']
  nlinarith [sq_nonneg (Real.sqrt t - c)]

theorem sqrtUp_spec {t : ℚ} (ht : 0 ≤ t) : 0 < sqrtUp t ∧ Real.sqrt t ≤ (sqrtUp t : ℝ) := by
  have h0 : 0 < (t + 1) / 2 := by linarith
  have h1 := newton_spec ht h0
  have h2 := newton_spec ht h1.1
  exact newton_spec ht h2.1

theorem pi_mem : piEncl.Mem Real.pi := by
  have h1 := Real.pi_gt_d6
  have h2 := Real.pi_lt_d6
  simp only [Ival.Mem, piEncl]
  constructor <;> norm_num <;> linarith

theorem pi_bounds : ((piEncl.1 : ℚ) : ℝ) ≤ Real.pi ∧ Real.pi ≤ ((piEncl.2 : ℚ) : ℝ) := pi_mem

/-- Jordan, lower: `2l/π⁺ ≤ sin t` for `0 ≤ l ≤ t ≤ u ≤ π⁻/2`. -/
theorem sin_lo1 {l u : ℚ} {t : ℝ} (hl : 0 ≤ l) (hu : u ≤ piEncl.1 / 2) (h1 : (l : ℝ) ≤ t)
    (h2 : t ≤ u) : ((2 * l / piEncl.2 : ℚ) : ℝ) ≤ Real.sin t := by
  obtain ⟨p1, p2⟩ := pi_bounds
  have hl' : (0 : ℝ) ≤ l := by exact_mod_cast hl
  have hu' : (u : ℝ) ≤ (piEncl.1 : ℝ) / 2 := by exact_mod_cast hu
  have hpi := Real.pi_pos
  have ht : 0 ≤ t := hl'.trans h1
  have hj := Real.mul_le_sin ht (by linarith)
  push_cast
  have e1 : 2 * (l : ℝ) / piEncl.2 ≤ 2 * l / Real.pi :=
    div_le_div_of_nonneg_left (by linarith) hpi p2
  have e2 : 2 * (l : ℝ) / Real.pi ≤ 2 * t / Real.pi := by gcongr
  rw [div_mul_eq_mul_div] at hj
  linarith

/-- `2 - 2u/π⁻ ≤ sin t` for `π⁺/2 ≤ l ≤ t ≤ u ≤ π⁻`. -/
theorem sin_lo2 {l u : ℚ} {t : ℝ} (hl : piEncl.2 / 2 ≤ l) (hu : u ≤ piEncl.1) (h1 : (l : ℝ) ≤ t)
    (h2 : t ≤ u) : ((2 - 2 * u / piEncl.1 : ℚ) : ℝ) ≤ Real.sin t := by
  obtain ⟨p1, p2⟩ := pi_bounds
  have hl' : (piEncl.2 : ℝ) / 2 ≤ l := by exact_mod_cast hl
  have hu' : (u : ℝ) ≤ piEncl.1 := by exact_mod_cast hu
  have hp1 : (0 : ℝ) < piEncl.1 := by norm_num [piEncl]
  have hpi := Real.pi_pos
  have hj := Real.mul_le_sin (x := Real.pi - t) (by linarith) (by linarith)
  rw [Real.sin_pi_sub] at hj
  push_cast
  have : 2 / Real.pi * (Real.pi - t) = 2 - 2 * t / Real.pi := by field_simp
  rw [this] at hj
  have hu0 : (0 : ℝ) ≤ u := by linarith
  have : 2 * (u : ℝ) / Real.pi ≤ 2 * u / piEncl.1 :=
    div_le_div_of_nonneg_left (by linarith) hp1 p1
  have : 2 * t / Real.pi ≤ 2 * u / Real.pi := by gcongr
  linarith

/-- `1 - 2u/π⁻ ≤ cos t` for `0 ≤ l ≤ t ≤ u ≤ π⁻/2`. -/
theorem cos_lo1 {l u : ℚ} {t : ℝ} (hl : 0 ≤ l) (hu : u ≤ piEncl.1 / 2) (h1 : (l : ℝ) ≤ t)
    (h2 : t ≤ u) : ((1 - 2 * u / piEncl.1 : ℚ) : ℝ) ≤ Real.cos t := by
  obtain ⟨p1, p2⟩ := pi_bounds
  have hl' : (0 : ℝ) ≤ l := by exact_mod_cast hl
  have hu' : (u : ℝ) ≤ (piEncl.1 : ℝ) / 2 := by exact_mod_cast hu
  have hp1 : (0 : ℝ) < piEncl.1 := by norm_num [piEncl]
  have hpi := Real.pi_pos
  have ht : 0 ≤ t := hl'.trans h1
  have hj := Real.one_sub_mul_le_cos ht (by linarith)
  push_cast
  have : 2 / Real.pi * t ≤ 2 * u / piEncl.1 := by
    rw [div_mul_eq_mul_div]
    calc 2 * t / Real.pi ≤ 2 * u / Real.pi := by gcongr
      _ ≤ 2 * u / piEncl.1 := div_le_div_of_nonneg_left (by linarith) hp1 p1
  linarith

/-- `cos t ≤ 1 - 2l/π⁺` for `π⁺/2 ≤ l ≤ t ≤ u ≤ π⁻`. -/
theorem cos_hi2 {l u : ℚ} {t : ℝ} (hl : piEncl.2 / 2 ≤ l) (hu : u ≤ piEncl.1) (h1 : (l : ℝ) ≤ t)
    (h2 : t ≤ u) : Real.cos t ≤ ((1 - 2 * l / piEncl.2 : ℚ) : ℝ) := by
  obtain ⟨p1, p2⟩ := pi_bounds
  have hl' : (piEncl.2 : ℝ) / 2 ≤ l := by exact_mod_cast hl
  have hu' : (u : ℝ) ≤ piEncl.1 := by exact_mod_cast hu
  have hpi := Real.pi_pos
  have hj := Real.one_sub_mul_le_cos (x := Real.pi - t) (by linarith) (by linarith)
  rw [Real.cos_pi_sub] at hj
  push_cast
  have : 2 / Real.pi * (Real.pi - t) = 2 - 2 * t / Real.pi := by field_simp
  rw [this] at hj
  have hl0 : (0 : ℝ) ≤ l := by linarith
  have : 2 * (l : ℝ) / piEncl.2 ≤ 2 * l / Real.pi :=
    div_le_div_of_nonneg_left (by linarith) hpi p2
  have : 2 * (l : ℝ) / Real.pi ≤ 2 * t / Real.pi := by gcongr
  linarith

/-- `1 - s²/2 ≤ cos s` with `s²` bounded by an enclosure of `s`. -/
theorem cos_lo_sq {J : Ival} {s : ℝ} (hs : J.Mem s) : ((1 - J.sq.2 / 2 : ℚ) : ℝ) ≤ Real.cos s := by
  obtain ⟨_, h⟩ := Ival.mem_sq hs
  have := Real.one_sub_sq_div_two_le_cos (x := s)
  push_cast; linarith

/-- `cos t ≤ 1 - 2t²/π²` on `[-π, π]`, with `t²` bounded below by an enclosure. -/
theorem cos_hi_sq {I : Ival} {t : ℝ} (hl : -piEncl.1 ≤ I.1) (hu : I.2 ≤ piEncl.1)
    (h1 : (I.1 : ℝ) ≤ t) (h2 : t ≤ I.2) :
    Real.cos t ≤ ((1 - 2 * I.sq.1 / (piEncl.2 * piEncl.2) : ℚ) : ℝ) := by
  obtain ⟨p1, p2⟩ := pi_bounds
  have hl' : -(piEncl.1 : ℝ) ≤ I.1 := by exact_mod_cast hl
  have hu' : (I.2 : ℝ) ≤ piEncl.1 := by exact_mod_cast hu
  have hpi := Real.pi_pos
  have ht : |t| ≤ Real.pi := abs_le.2 ⟨by linarith, by linarith⟩
  have hc := Real.cos_le_one_sub_mul_cos_sq ht
  obtain ⟨s1, _⟩ := Ival.mem_sq ⟨h1, h2⟩
  have hs0 : (0 : ℝ) ≤ (I.sq.1 : ℝ) := by
    unfold Ival.sq
    split_ifs
    · push_cast; nlinarith [sq_nonneg (I.1 : ℝ)]
    · push_cast; nlinarith [sq_nonneg (I.2 : ℝ)]
    · simp
  have hp2 : (0 : ℝ) < (piEncl.2 : ℝ) := by linarith
  have k1 : 2 * (I.sq.1 : ℝ) / ((piEncl.2 : ℝ) * piEncl.2) ≤ 2 * I.sq.1 / Real.pi ^ 2 := by
    rw [sq]
    exact div_le_div_of_nonneg_left (by linarith) (by positivity)
      (mul_le_mul p2 p2 hpi.le hp2.le)
  have k2 : 2 * (I.sq.1 : ℝ) / Real.pi ^ 2 ≤ 2 / Real.pi ^ 2 * t ^ 2 := by
    rw [div_mul_eq_mul_div]; gcongr
  push_cast
  linarith

theorem max_le_of {a b : ℚ} {t : ℝ} (ha : (a : ℝ) ≤ t) (hb : (b : ℝ) ≤ t) :
    ((max a b : ℚ) : ℝ) ≤ t := by
  rw [Rat.cast_max]; exact max_le ha hb

theorem le_min_of {a b : ℚ} {t : ℝ} (ha : t ≤ (a : ℝ)) (hb : t ≤ (b : ℝ)) :
    t ≤ ((min a b : ℚ) : ℝ) := by
  rw [Rat.cast_min]; exact le_min ha hb

theorem sinEncl_mem {I : Ival} {t : ℝ} (ht : I.Mem t) : (sinEncl I).Mem (Real.sin t) := by
  obtain ⟨h1, h2⟩ := ht
  obtain ⟨p1, p2⟩ := pi_bounds
  constructor
  · refine max_le_of (max_le_of (by push_cast; exact Real.neg_one_le_sin t) ?_)
      (max_le_of ?_ (max_le_of ?_ ?_))
    · have := cos_lo_sq (J := (I.1 - piEncl.2 / 2, I.2 - piEncl.1 / 2)) (s := t - Real.pi / 2)
        ⟨by push_cast; linarith, by push_cast; linarith⟩
      rwa [Real.cos_sub_pi_div_two] at this
    · split_ifs with h
      · have : t ≤ 0 := h2.trans (by exact_mod_cast h)
        exact h1.trans (Real.le_sin this)
      · push_cast; exact Real.neg_one_le_sin t
    · split_ifs with h
      · exact sin_lo1 h.1 h.2 h1 h2
      · push_cast; exact Real.neg_one_le_sin t
    · split_ifs with h
      · exact sin_lo2 h.1 h.2 h1 h2
      · push_cast; exact Real.neg_one_le_sin t
  · refine le_min_of (le_min_of (by push_cast; exact Real.sin_le_one t) ?_)
      (le_min_of ?_ (le_min_of ?_ ?_))
    · have := cos_lo_sq (J := (I.1 + piEncl.1 / 2, I.2 + piEncl.2 / 2)) (s := t + Real.pi / 2)
        ⟨by push_cast; linarith, by push_cast; linarith⟩
      rw [Real.cos_add_pi_div_two] at this
      have e : ((-1 + (Ival.sq (I.1 + piEncl.1 / 2, I.2 + piEncl.2 / 2)).2 / 2 : ℚ) : ℝ) =
          -((1 - (Ival.sq (I.1 + piEncl.1 / 2, I.2 + piEncl.2 / 2)).2 / 2 : ℚ) : ℝ) := by
        push_cast; ring
      rw [e]; linarith
    · split_ifs with h
      · have : (0 : ℝ) ≤ t := (by exact_mod_cast h : (0 : ℝ) ≤ I.1).trans h1
        exact (Real.sin_le this).trans h2
      · push_cast; exact Real.sin_le_one t
    · split_ifs with h
      · have := sin_lo1 (l := -I.2) (u := -I.1) (t := -t) (by linarith [h.2])
          (by linarith [h.1]) (by push_cast; linarith) (by push_cast; linarith)
        rw [Real.sin_neg] at this
        have e : ((2 * -I.2 / piEncl.2 : ℚ) : ℝ) = -((2 * I.2 / piEncl.2 : ℚ) : ℝ) := by
          push_cast; ring
        rw [e] at this; linarith
      · push_cast; exact Real.sin_le_one t
    · split_ifs with h
      · have := sin_lo2 (l := -I.2) (u := -I.1) (t := -t) (by linarith [h.2])
          (by linarith [h.1]) (by push_cast; linarith) (by push_cast; linarith)
        rw [Real.sin_neg] at this
        have e : ((2 - 2 * -I.1 / piEncl.1 : ℚ) : ℝ) = -((-2 - 2 * I.1 / piEncl.1 : ℚ) : ℝ) := by
          push_cast; ring
        rw [e] at this; linarith
      · push_cast; exact Real.sin_le_one t

theorem cosEncl_mem {I : Ival} {t : ℝ} (ht : I.Mem t) : (cosEncl I).Mem (Real.cos t) := by
  obtain ⟨h1, h2⟩ := ht
  constructor
  · refine max_le_of (by push_cast; exact Real.neg_one_le_cos t) (max_le_of ?_ (max_le_of ?_ ?_))
    · obtain ⟨_, hs⟩ := Ival.mem_sq ⟨h1, h2⟩
      have := Real.one_sub_sq_div_two_le_cos (x := t)
      push_cast; linarith
    · split_ifs with h
      · exact cos_lo1 h.1 h.2 h1 h2
      · push_cast; exact Real.neg_one_le_cos t
    · split_ifs with h
      · have := cos_lo1 (l := -I.2) (u := -I.1) (t := -t) (by linarith [h.2])
          (by linarith [h.1]) (by push_cast; linarith) (by push_cast; linarith)
        rw [Real.cos_neg] at this
        have e : ((1 - 2 * -I.1 / piEncl.1 : ℚ) : ℝ) = ((1 + 2 * I.1 / piEncl.1 : ℚ) : ℝ) := by
          push_cast; ring
        rw [e] at this; exact this
      · push_cast; exact Real.neg_one_le_cos t
  · refine le_min_of (le_min_of (le_min_of (by push_cast; exact Real.cos_le_one t) ?_) ?_)
      (le_min_of ?_ ?_)
    · obtain ⟨p1, p2⟩ := pi_bounds
      have := cos_lo_sq (J := (I.1 - piEncl.2, I.2 - piEncl.1)) (s := t - Real.pi)
        ⟨by push_cast; linarith, by push_cast; linarith⟩
      rw [Real.cos_sub_pi] at this
      have e : ((-1 + (Ival.sq (I.1 - piEncl.2, I.2 - piEncl.1)).2 / 2 : ℚ) : ℝ) =
          -((1 - (Ival.sq (I.1 - piEncl.2, I.2 - piEncl.1)).2 / 2 : ℚ) : ℝ) := by
        push_cast; ring
      rw [e]; linarith
    · split_ifs with h
      · exact cos_hi_sq h.1 h.2 h1 h2
      · push_cast; exact Real.cos_le_one t
    · split_ifs with h
      · exact cos_hi2 h.1 h.2 h1 h2
      · push_cast; exact Real.cos_le_one t
    · split_ifs with h
      · have := cos_hi2 (l := -I.2) (u := -I.1) (t := -t) (by linarith [h.2])
          (by linarith [h.1]) (by push_cast; linarith) (by push_cast; linarith)
        rw [Real.cos_neg] at this
        have e : ((1 - 2 * -I.2 / piEncl.2 : ℚ) : ℝ) = ((1 + 2 * I.2 / piEncl.2 : ℚ) : ℝ) := by
          push_cast; ring
        rw [e] at this; exact this
      · push_cast; exact Real.cos_le_one t

theorem sqrtPi_bounds : ((sqrtPiLo : ℚ) : ℝ) ≤ √Real.pi ∧ √Real.pi ≤ ((sqrtPiHi : ℚ) : ℝ) := by
  obtain ⟨p1, p2⟩ := pi_bounds
  have e1 : ((sqrtPiLo : ℚ) : ℝ) = √(((sqrtPiLo : ℚ) : ℝ) ^ 2) :=
    (Real.sqrt_sq (by norm_num [sqrtPiLo])).symm
  have e2 : ((sqrtPiHi : ℚ) : ℝ) = √(((sqrtPiHi : ℚ) : ℝ) ^ 2) :=
    (Real.sqrt_sq (by norm_num [sqrtPiHi])).symm
  constructor
  · rw [e1]; apply Real.sqrt_le_sqrt
    have : ((sqrtPiLo : ℚ) : ℝ) ^ 2 ≤ ((piEncl.1 : ℚ) : ℝ) := by
      norm_num [sqrtPiLo, piEncl]
    linarith
  · rw [e2]; apply Real.sqrt_le_sqrt
    have : ((piEncl.2 : ℚ) : ℝ) ≤ ((sqrtPiHi : ℚ) : ℝ) ^ 2 := by
      norm_num [sqrtPiHi, piEncl]
    linarith

/-- `a·c ≤ ∫₀ᵃ f ≤ a·d` when `c ≤ f ≤ d` on `[0, a]`. -/
theorem integral_bounds {f : ℝ → ℝ} (hf : Continuous f) {a c d : ℝ} (ha : 0 ≤ a)
    (h : ∀ s ∈ Set.Icc 0 a, c ≤ f s ∧ f s ≤ d) :
    a * c ≤ ∫ s in (0 : ℝ)..a, f s ∧ ∫ s in (0 : ℝ)..a, f s ≤ a * d := by
  have hi : IntervalIntegrable f MeasureTheory.volume 0 a := hf.intervalIntegrable _ _
  have l := intervalIntegral.integral_mono_on ha intervalIntegrable_const hi
    (fun s hs => (h s hs).1)
  have r := intervalIntegral.integral_mono_on ha hi intervalIntegrable_const
    (fun s hs => (h s hs).2)
  simp only [intervalIntegral.integral_const, sub_zero, smul_eq_mul] at l r
  exact ⟨l, r⟩

theorem erf_mono : Monotone Alkahest.Kernel.erf :=
  monotone_of_deriv_nonneg (fun x => (erf_hasDerivAt x).differentiableAt)
    (fun x => by rw [(erf_hasDerivAt x).deriv]; positivity)

theorem erfi_mono : Monotone Alkahest.Kernel.erfi :=
  monotone_of_deriv_nonneg (fun x => (erfi_hasDerivAt x).differentiableAt)
    (fun x => by rw [(erfi_hasDerivAt x).deriv]; positivity)

theorem erf_mem {I : Ival} {t : ℝ} (h0 : 0 ≤ I.1) (h1 : (I.1 : ℝ) ≤ t) (h2 : t ≤ I.2) :
    Ival.Mem (2 * I.1 * expLo (-(I.1 * I.1)) / sqrtPiHi, 2 * I.2 / sqrtPiLo)
      (Fn.eval .erf t) := by
  obtain ⟨s1, s2⟩ := sqrtPi_bounds
  have hs0 : (0 : ℝ) < √Real.pi := Real.sqrt_pos.2 Real.pi_pos
  have h0' : (0 : ℝ) ≤ I.1 := by exact_mod_cast h0
  have hu : (0 : ℝ) ≤ I.2 := h0'.trans (h1.trans h2)
  have hlo : (0 : ℝ) < ((sqrtPiLo : ℚ) : ℝ) := by norm_num [sqrtPiLo]
  simp only [Fn.eval, Ival.Mem]
  constructor
  · -- erf l ≥ 2/√π · l · exp(-l²)
    have hb := (integral_bounds (f := fun s => Real.exp (-s ^ 2)) (by fun_prop) h0'
      (c := Real.exp (-(I.1 : ℝ) ^ 2)) (d := 1) (fun s hs => ⟨Real.exp_le_exp.2 (by
        have := hs.1; have := hs.2; nlinarith), Real.exp_le_one_iff.2 (by nlinarith)⟩)).1
    have hel := expLo_le (-(I.1 * I.1))
    push_cast at hel
    have hel' : ((expLo (-(I.1 * I.1)) : ℚ) : ℝ) ≤ Real.exp (-(I.1 : ℝ) ^ 2) := by
      simpa [sq] using hel
    have hmono := erf_mono h1
    unfold Alkahest.Kernel.erf at hmono
    have hE0 : (0 : ℝ) ≤ Real.exp (-(I.1 : ℝ) ^ 2) := (Real.exp_pos _).le
    by_cases hneg : ((expLo (-(I.1 * I.1)) : ℚ) : ℝ) < 0
    · -- the bound is negative while erf t ≥ 0
      have hint0 : 0 ≤ ∫ s in (0 : ℝ)..I.1, Real.exp (-s ^ 2) := by nlinarith
      push_cast
      have hl : 2 * (I.1 : ℝ) * ((expLo (-(I.1 * I.1)) : ℚ) : ℝ) / ((sqrtPiHi : ℚ) : ℝ) ≤ 0 :=
        div_nonpos_of_nonpos_of_nonneg (by nlinarith) (by norm_num [sqrtPiHi])
      refine hl.trans (le_trans ?_ hmono)
      positivity
    · replace hneg := not_lt.1 hneg
      push_cast
      calc 2 * (I.1 : ℝ) * ((expLo (-(I.1 * I.1)) : ℚ) : ℝ) / ((sqrtPiHi : ℚ) : ℝ)
          ≤ 2 * (I.1 : ℝ) * ((expLo (-(I.1 * I.1)) : ℚ) : ℝ) / √Real.pi :=
            div_le_div_of_nonneg_left (by positivity) hs0 s2
        _ ≤ 2 * ((I.1 : ℝ) * Real.exp (-(I.1 : ℝ) ^ 2)) / √Real.pi :=
            div_le_div_of_nonneg_right (by nlinarith) hs0.le
        _ = 2 / √Real.pi * ((I.1 : ℝ) * Real.exp (-(I.1 : ℝ) ^ 2)) := by ring
        _ ≤ 2 / √Real.pi * ∫ s in (0 : ℝ)..I.1, Real.exp (-s ^ 2) := by gcongr
        _ ≤ _ := hmono
  · have hb := (integral_bounds (f := fun s => Real.exp (-s ^ 2)) (by fun_prop) hu
      (c := 0) (d := 1) (fun s _ => ⟨(Real.exp_pos _).le,
        Real.exp_le_one_iff.2 (by nlinarith)⟩)).2
    have hmono := erf_mono h2
    unfold Alkahest.Kernel.erf at hmono
    push_cast
    calc _ ≤ 2 / √Real.pi * ∫ s in (0 : ℝ)..I.2, Real.exp (-s ^ 2) := hmono
      _ ≤ 2 / √Real.pi * ((I.2 : ℝ) * 1) := by gcongr
      _ = 2 * (I.2 : ℝ) / √Real.pi := by ring
      _ ≤ 2 * (I.2 : ℝ) / ((sqrtPiLo : ℚ) : ℝ) :=
          div_le_div_of_nonneg_left (by positivity) hlo s1

theorem erfi_mem {I : Ival} {t : ℝ} {h : ℚ} (h0 : 0 ≤ I.1) (hh : expHi (I.2 * I.2) = some h)
    (h1 : (I.1 : ℝ) ≤ t) (h2 : t ≤ I.2) :
    Ival.Mem (2 * I.1 / sqrtPiHi, 2 * I.2 * h / sqrtPiLo) (Fn.eval .erfi t) := by
  obtain ⟨s1, s2⟩ := sqrtPi_bounds
  have hs0 : (0 : ℝ) < √Real.pi := Real.sqrt_pos.2 Real.pi_pos
  have h0' : (0 : ℝ) ≤ I.1 := by exact_mod_cast h0
  have hu : (0 : ℝ) ≤ I.2 := h0'.trans (h1.trans h2)
  have hlo : (0 : ℝ) < ((sqrtPiLo : ℚ) : ℝ) := by norm_num [sqrtPiLo]
  simp only [Fn.eval, Ival.Mem]
  constructor
  · have hb := (integral_bounds (f := fun s => Real.exp (s ^ 2)) (by fun_prop) h0'
      (c := 1) (d := Real.exp ((I.1 : ℝ) ^ 2)) (fun s hs => ⟨Real.one_le_exp (by positivity),
        Real.exp_le_exp.2 (by have := hs.1; have := hs.2; nlinarith)⟩)).1
    have hmono := erfi_mono h1
    unfold Alkahest.Kernel.erfi at hmono
    push_cast
    calc 2 * (I.1 : ℝ) / ((sqrtPiHi : ℚ) : ℝ) ≤ 2 * (I.1 : ℝ) / √Real.pi :=
          div_le_div_of_nonneg_left (by positivity) hs0 s2
      _ = 2 / √Real.pi * ((I.1 : ℝ) * 1) := by ring
      _ ≤ 2 / √Real.pi * ∫ s in (0 : ℝ)..I.1, Real.exp (s ^ 2) := by gcongr
      _ ≤ _ := hmono
  · have hE := le_expHi hh
    push_cast at hE
    have hE' : Real.exp ((I.2 : ℝ) ^ 2) ≤ (h : ℝ) := by simpa [sq] using hE
    have hb := (integral_bounds (f := fun s => Real.exp (s ^ 2)) (by fun_prop) hu
      (c := 0) (d := Real.exp ((I.2 : ℝ) ^ 2)) (fun s hs => ⟨(Real.exp_pos _).le,
        Real.exp_le_exp.2 (by have := hs.1; have := hs.2; nlinarith)⟩)).2
    have hmono := erfi_mono h2
    unfold Alkahest.Kernel.erfi at hmono
    have hh0 : (0 : ℝ) ≤ (h : ℝ) := (Real.exp_pos _).le.trans hE'
    push_cast
    calc _ ≤ 2 / √Real.pi * ∫ s in (0 : ℝ)..I.2, Real.exp (s ^ 2) := hmono
      _ ≤ 2 / √Real.pi * ((I.2 : ℝ) * Real.exp ((I.2 : ℝ) ^ 2)) := by gcongr
      _ ≤ 2 / √Real.pi * ((I.2 : ℝ) * (h : ℝ)) := by gcongr
      _ = 2 * (I.2 : ℝ) * (h : ℝ) / √Real.pi := by ring
      _ ≤ 2 * (I.2 : ℝ) * (h : ℝ) / ((sqrtPiLo : ℚ) : ℝ) :=
          div_le_div_of_nonneg_left (by positivity) hlo s1

/-- `min t 1 ≤ t ^ e ≤ max t 1` for `t ≥ 0`, `e ∈ [0, 1]`. -/
theorem rpow_between {t e : ℝ} (ht : 0 ≤ t) (he0 : 0 ≤ e) (he1 : e ≤ 1) :
    min t 1 ≤ t ^ e ∧ t ^ e ≤ max t 1 := by
  rcases eq_or_lt_of_le ht with rfl | ht'
  · rcases eq_or_lt_of_le he0 with rfl | he
    · simp
    · simp [Real.zero_rpow he.ne']
  · rcases le_total t 1 with h | h
    · have a : t ≤ t ^ e := by
        simpa using Real.rpow_le_rpow_of_exponent_ge ht' h he1
      have b : t ^ e ≤ 1 := Real.rpow_le_one ht'.le h he0
      exact ⟨(min_le_left _ _).trans a, b.trans (le_max_right _ _)⟩
    · have a : 1 ≤ t ^ e := Real.one_le_rpow h he0
      have b : t ^ e ≤ t := by simpa using Real.rpow_le_rpow_of_exponent_le h he1
      exact ⟨(min_le_right _ _).trans a, b.trans (le_max_left _ _)⟩

theorem root_mem (q : Nat) {I : Ival} {t : ℝ} (h0 : 0 ≤ I.1) (h1 : (I.1 : ℝ) ≤ t)
    (h2 : t ≤ I.2) :
    (rootEncl I).Mem (Fn.eval (.root q) t) := by
  have h0' : (0 : ℝ) ≤ I.1 := by exact_mod_cast h0
  have ht : 0 ≤ t := h0'.trans h1
  have he0 : (0 : ℝ) ≤ 1 / (q : ℝ) := by positivity
  have he1 : 1 / (q : ℝ) ≤ 1 := by
    rcases Nat.eq_zero_or_pos q with rfl | hq
    · simp
    · rw [div_le_one (by exact_mod_cast hq)]; exact_mod_cast hq
  obtain ⟨a, b⟩ := rpow_between ht he0 he1
  simp only [Fn.eval, Ival.Mem, rootEncl]
  constructor
  · split_ifs with h
    · have h' : (1 : ℝ) ≤ I.1 := by exact_mod_cast h
      push_cast; exact le_trans (le_min (h'.trans h1) le_rfl) a
    · exact le_trans (le_min h1 (by exact_mod_cast (not_le.1 h).le)) a
  · split_ifs with h
    · push_cast
      exact b.trans (max_le (h2.trans (by exact_mod_cast h)) le_rfl)
    · exact b.trans (max_le h2 (by exact_mod_cast (not_le.1 h).le))

theorem Ival.mem_shift {I : Ival} {t : ℝ} (k : Int) (ht : I.Mem t) :
    (I.shift k).Mem (t - k * (2 * Real.pi)) := by
  obtain ⟨h1, h2⟩ := ht
  obtain ⟨p1, p2⟩ := pi_bounds
  unfold Ival.shift
  split_ifs with hk
  · have hk' : (0 : ℝ) ≤ k := by exact_mod_cast hk
    constructor <;> push_cast <;> nlinarith
  · have hk' : (k : ℝ) < 0 := by exact_mod_cast (not_le.1 hk)
    constructor <;> push_cast <;> nlinarith

theorem exp_cast_neg (q : ℚ) : Real.exp ((-q : ℚ) : ℝ) = Real.exp (-(q : ℝ)) := by push_cast; rfl

theorem sinh_mem {I : Ival} {t : ℝ} {h k : ℚ} (hh : expHi I.2 = some h) (hk : expHi (-I.1) = some k)
    (h1 : (I.1 : ℝ) ≤ t) (h2 : t ≤ I.2) :
    Ival.Mem ((expLo I.1 - k) / 2, (h - expLo (-I.2)) / 2) (Real.sinh t) := by
  have e1 := le_expHi hh
  have e2 := le_expHi hk
  have l1 := expLo_le I.1
  have l2 := expLo_le (-I.2)
  rw [exp_cast_neg] at e2 l2
  have m1 : Real.sinh I.1 ≤ Real.sinh t := Real.sinh_le_sinh.2 h1
  have m2 : Real.sinh t ≤ Real.sinh I.2 := Real.sinh_le_sinh.2 h2
  rw [Real.sinh_eq (I.1 : ℝ)] at m1
  rw [Real.sinh_eq (I.2 : ℝ)] at m2
  constructor <;> push_cast <;> linarith

theorem cosh_mem {I J : Ival} {t : ℝ} (h : coshEncl I = some J) (h1 : (I.1 : ℝ) ≤ t)
    (h2 : t ≤ I.2) : J.Mem (Real.cosh t) := by
  unfold coshEncl at h
  split at h
  · rename_i a b c d ha hb hc hd
    simp only [Option.some.injEq] at h; subst h
    have ea := le_expHi ha
    have eb := le_expHi hb
    have ec := le_expHi hc
    have ed := le_expHi hd
    rw [exp_cast_neg] at eb ed
    have ch : ∀ v : ℝ, Real.cosh v = (Real.exp v + Real.exp (-v)) / 2 := Real.cosh_eq
    constructor
    · show (((if 0 ≤ I.1 then (expLo I.1 + expLo (-I.1)) / 2
          else if I.2 ≤ 0 then (expLo I.2 + expLo (-I.2)) / 2 else 1 : ℚ)) : ℝ) ≤ Real.cosh t
      split_ifs with hl hu
      · have hl' : (0 : ℝ) ≤ I.1 := by exact_mod_cast hl
        have m : Real.cosh I.1 ≤ Real.cosh t := Real.cosh_le_cosh.2 (by
          rw [abs_of_nonneg hl', abs_of_nonneg (by linarith)]; exact h1)
        have l1 := expLo_le I.1
        have l2 := expLo_le (-I.1)
        rw [exp_cast_neg] at l2
        rw [ch] at m
        push_cast; linarith
      · have hu' : (I.2 : ℝ) ≤ 0 := by exact_mod_cast hu
        have m : Real.cosh I.2 ≤ Real.cosh t := Real.cosh_le_cosh.2 (by
          rw [abs_of_nonpos hu', abs_of_nonpos (by linarith)]; linarith)
        have l1 := expLo_le I.2
        have l2 := expLo_le (-I.2)
        rw [exp_cast_neg] at l2
        rw [ch] at m
        push_cast; linarith
      · push_cast; exact Real.one_le_cosh t
    · show Real.cosh t ≤ ((max ((a + b) / 2) ((c + d) / 2) : ℚ) : ℝ)
      push_cast
      have hab : |t| ≤ max |(I.1 : ℝ)| |(I.2 : ℝ)| := by
        rcases le_total 0 t with ht | ht
        · rw [abs_of_nonneg ht]
          exact le_max_of_le_right (le_trans h2 (le_abs_self _))
        · rw [abs_of_nonpos ht]
          exact le_max_of_le_left (by rw [abs_of_nonpos (by linarith)]; linarith)
      rcases le_total |(I.1 : ℝ)| |(I.2 : ℝ)| with hl | hl
      · rw [max_eq_right hl] at hab
        have m := Real.cosh_le_cosh.2 hab
        rw [ch (I.2 : ℝ)] at m
        exact le_max_of_le_right (by linarith)
      · rw [max_eq_left hl] at hab
        have m := Real.cosh_le_cosh.2 hab
        rw [ch (I.1 : ℝ)] at m
        exact le_max_of_le_left (by linarith)
  · simp at h

/-- `arsinh v = log y` with `y = v + √(1 + v²)`. -/
theorem arsinh_bounds_nonneg {v : ℝ} (hv : 0 ≤ v) : v / (1 + v) ≤ Real.arsinh v ∧
    Real.arsinh v ≤ 2 * v := by
  have hs1 : 1 ≤ Real.sqrt (1 + v ^ 2) := by
    have := Real.sqrt_le_sqrt (show (1 : ℝ) ≤ 1 + v ^ 2 by nlinarith)
    simpa using this
  have hs2 : Real.sqrt (1 + v ^ 2) ≤ 1 + v := by
    rw [Real.sqrt_le_left (by linarith)]; nlinarith
  have hy : 0 < v + Real.sqrt (1 + v ^ 2) := by linarith
  have e : Real.arsinh v = Real.log (v + Real.sqrt (1 + v ^ 2)) := rfl
  refine ⟨?_, ?_⟩
  · rw [e]
    have := Real.one_sub_inv_le_log_of_pos hy
    have h1v : (0 : ℝ) < 1 + v := by linarith
    have : 1 - (1 + v)⁻¹ ≤ 1 - (v + Real.sqrt (1 + v ^ 2))⁻¹ := by
      have := inv_anti₀ h1v (show 1 + v ≤ v + Real.sqrt (1 + v ^ 2) by linarith)
      linarith
    have hq : v / (1 + v) = 1 - (1 + v)⁻¹ := by field_simp; ring
    linarith
  · rw [e]
    have := Real.log_le_sub_one_of_pos hy
    linarith

theorem arsinhEncl_mem {I : Ival} {t : ℝ} (h1 : (I.1 : ℝ) ≤ t) (h2 : t ≤ I.2) :
    (arsinhEncl I).Mem (Real.arsinh t) := by
  have m1 : Real.arsinh I.1 ≤ Real.arsinh t := Real.arsinh_le_arsinh.2 h1
  have m2 : Real.arsinh t ≤ Real.arsinh I.2 := Real.arsinh_le_arsinh.2 h2
  unfold arsinhEncl
  constructor
  · show (((if 0 ≤ I.1 then I.1 / (1 + I.1) else 2 * I.1 : ℚ)) : ℝ) ≤ Real.arsinh t
    split_ifs with hl
    · have hl' : (0 : ℝ) ≤ I.1 := by exact_mod_cast hl
      push_cast; exact (arsinh_bounds_nonneg hl').1.trans m1
    · have hl' : (I.1 : ℝ) < 0 := by exact_mod_cast (not_le.1 hl)
      have := (arsinh_bounds_nonneg (v := -(I.1 : ℝ)) (by linarith)).2
      rw [Real.arsinh_neg] at this
      push_cast; linarith
  · show Real.arsinh t ≤ (((if I.2 ≤ 0 then I.2 / (1 - I.2) else 2 * I.2 : ℚ)) : ℝ)
    split_ifs with hu
    · have hu' : (I.2 : ℝ) ≤ 0 := by exact_mod_cast hu
      have := (arsinh_bounds_nonneg (v := -(I.2 : ℝ)) (by linarith)).1
      rw [Real.arsinh_neg] at this
      have hq : -(I.2 : ℝ) / (1 + -(I.2 : ℝ)) = -((I.2 : ℝ) / (1 - I.2)) := by
        rw [neg_div, show (1 : ℝ) + -(I.2 : ℝ) = 1 - I.2 by ring]
      rw [hq] at this
      push_cast; linarith
    · have hu' : (0 : ℝ) < I.2 := by exact_mod_cast (not_le.1 hu)
      push_cast; exact m2.trans (arsinh_bounds_nonneg hu'.le).2

theorem fnEncl_sound {f : Fn} {I J : Ival} {t : ℝ} (h : fnEncl f I = some J) (ht : I.Mem t) :
    J.Mem (f.eval t) := by
  obtain ⟨h1, h2⟩ := ht
  cases f with
  | exp =>
    simp only [fnEncl, Option.map_eq_some_iff] at h
    obtain ⟨hi, hh, rfl⟩ := h
    exact ⟨(expLo_le _).trans (Real.exp_le_exp.2 h1), (Real.exp_le_exp.2 h2).trans (le_expHi hh)⟩
  | log =>
    simp only [fnEncl] at h
    split_ifs at h with ha hb <;> simp only [Option.some.injEq] at h <;> subst h
    · exact log_mem_pos ha h1 h2
    · exact log_mem_neg hb h1 h2
  | logabs =>
    simp only [fnEncl] at h
    have e : Fn.eval .logabs t = Real.log t := Real.log_abs t
    rw [e]
    split_ifs at h with ha hb <;> simp only [Option.some.injEq] at h <;> subst h
    · exact log_mem_pos ha h1 h2
    · exact log_mem_neg hb h1 h2
  | sqrt =>
    simp only [fnEncl, Option.some.injEq] at h
    subst h
    refine ⟨?_, ?_⟩
    · show ((if 0 < I.1 then I.1 / sqrtUp I.1 else 0 : ℚ) : ℝ) ≤ Real.sqrt t
      split_ifs with ha
      · have ha' : (0 : ℝ) < I.1 := by exact_mod_cast ha
        obtain ⟨hp, hu⟩ := sqrtUp_spec ha.le
        have hp' : (0 : ℝ) < sqrtUp I.1 := by exact_mod_cast hp
        have hs := Real.sqrt_le_sqrt h1
        have hsq := Real.sq_sqrt ha'.le
        have hl : (I.1 : ℝ) / sqrtUp I.1 ≤ Real.sqrt I.1 := by
          rw [div_le_iff₀ hp']
          nlinarith [Real.sqrt_nonneg (I.1 : ℝ)]
        push_cast
        exact hl.trans hs
      · simp [Real.sqrt_nonneg]
    · show Real.sqrt t ≤ ((if 0 ≤ I.2 then sqrtUp I.2 else 0 : ℚ) : ℝ)
      split_ifs with hb
      · exact (Real.sqrt_le_sqrt h2).trans (sqrtUp_spec hb).2
      · have hb' : (I.2 : ℝ) < 0 := by exact_mod_cast (not_le.1 hb)
        simp [Real.sqrt_eq_zero'.2 (by linarith : t ≤ 0)]
  | sin =>
    simp only [fnEncl, Option.some.injEq] at h; subst h
    have := sinEncl_mem (Ival.mem_shift (turns I) ⟨h1, h2⟩)
    rwa [Real.sin_sub_int_mul_two_pi] at this
  | cos =>
    simp only [fnEncl, Option.some.injEq] at h; subst h
    have := cosEncl_mem (Ival.mem_shift (turns I) ⟨h1, h2⟩)
    rwa [Real.cos_sub_int_mul_two_pi] at this
  | sinh =>
    simp only [fnEncl] at h
    split at h
    · rename_i hh kk ehh ekk
      simp only [Option.some.injEq] at h; subst h
      exact sinh_mem ehh ekk h1 h2
    · simp at h
  | cosh =>
    simp only [fnEncl] at h
    exact cosh_mem h h1 h2
  | arsinh =>
    simp only [fnEncl, Option.some.injEq] at h; subst h
    exact arsinhEncl_mem h1 h2
  | tanh =>
    simp only [fnEncl, Option.some.injEq] at h; subst h
    exact ⟨by push_cast; exact (Real.neg_one_lt_tanh t).le, by push_cast; exact (Real.tanh_lt_one t).le⟩
  | atan =>
    simp only [fnEncl, Option.some.injEq] at h; subst h
    have := Real.pi_lt_four
    simp only [Ival.Mem, Fn.eval]
    exact ⟨by push_cast; linarith [Real.neg_pi_div_two_lt_arctan t],
      by push_cast; linarith [Real.arctan_lt_pi_div_two t]⟩
  | asin =>
    simp only [fnEncl, Option.some.injEq] at h; subst h
    have := Real.pi_lt_four
    simp only [Ival.Mem, Fn.eval]
    exact ⟨by push_cast; linarith [Real.neg_pi_div_two_le_arcsin t],
      by push_cast; linarith [Real.arcsin_le_pi_div_two t]⟩
  | acos =>
    simp only [fnEncl, Option.some.injEq] at h; subst h
    have := Real.pi_lt_four
    simp only [Ival.Mem, Fn.eval]
    exact ⟨by push_cast; exact Real.arccos_nonneg t, by push_cast; linarith [Real.arccos_le_pi t]⟩
  | tan =>
    simp only [fnEncl, Option.map_eq_some_iff] at h
    obtain ⟨K, hK, rfl⟩ := h
    have hs := sinEncl_mem (Ival.mem_shift (turns I) ⟨h1, h2⟩)
    have hc := cosEncl_mem (Ival.mem_shift (turns I) ⟨h1, h2⟩)
    rw [Real.sin_sub_int_mul_two_pi] at hs
    rw [Real.cos_sub_int_mul_two_pi] at hc
    simp only [Fn.eval, Real.tan_eq_sin_div_cos, div_eq_mul_inv]
    exact Ival.mem_mul hs (Ival.mem_inv hK hc)
  | erf =>
    simp only [fnEncl] at h
    split_ifs at h with h0
    simp only [Option.some.injEq] at h; subst h
    exact erf_mem h0 h1 h2
  | erfc =>
    simp only [fnEncl] at h
    split_ifs at h with h0
    simp only [Option.some.injEq] at h; subst h
    obtain ⟨e1, e2⟩ := erf_mem h0 h1 h2
    simp only [Fn.eval, Alkahest.Kernel.erfc] at e1 e2 ⊢
    constructor <;> push_cast at e1 e2 ⊢ <;> linarith
  | erfi =>
    simp only [fnEncl] at h
    split_ifs at h with h0
    simp only [Option.map_eq_some_iff] at h
    obtain ⟨hh, hhh, rfl⟩ := h
    exact erfi_mem h0 hhh h1 h2
  | root q =>
    simp only [fnEncl] at h
    split_ifs at h with h0
    simp only [Option.some.injEq] at h; subst h
    exact root_mem q h0 h1 h2
  | Si | Ci | Shi | Chi | fresnelS | fresnelC | Ei | li | dilog =>
    simp only [fnEncl, reduceCtorEq] at h

theorem encl_sound {lo hi : ℚ} {ps : List ℝ} {x : ℝ} (hx1 : (lo : ℝ) ≤ x) (hx2 : x ≤ (hi : ℝ)) :
    ∀ {e : AExpr} {I : Ival}, encl lo hi e = some I → I.Mem (e.eval (x :: ps))
  | .var i, I, h => by
    simp only [encl] at h
    split_ifs at h with hi0
    · simp only [Option.some.injEq] at h; subst h; subst hi0
      exact ⟨hx1, hx2⟩
  | .zero, I, h => by simp only [encl, Option.some.injEq] at h; subst h; simp [Ival.Mem, AExpr.eval]
  | .one, I, h => by simp only [encl, Option.some.injEq] at h; subst h; simp [Ival.Mem, AExpr.eval]
  | .lit n, I, h => by simp only [encl, Option.some.injEq] at h; subst h; simp [Ival.Mem, AExpr.eval]
  | .pi, I, h => by simp only [encl, Option.some.injEq] at h; subst h; exact pi_mem
  | .add a b, I, h => by
    simp only [encl] at h
    split at h
    · rename_i J K ha hb
      simp only [Option.some.injEq] at h; subst h
      obtain ⟨a1, a2⟩ := encl_sound hx1 hx2 ha
      obtain ⟨b1, b2⟩ := encl_sound hx1 hx2 hb
      simp only [Ival.Mem, AExpr.eval, Rat.cast_add]
      constructor <;> linarith
    · simp at h
  | .sub a b, I, h => by
    simp only [encl] at h
    split at h
    · rename_i J K ha hb
      simp only [Option.some.injEq] at h; subst h
      obtain ⟨a1, a2⟩ := encl_sound hx1 hx2 ha
      obtain ⟨b1, b2⟩ := encl_sound hx1 hx2 hb
      simp only [Ival.Mem, AExpr.eval, Rat.cast_sub]
      constructor <;> linarith
    · simp at h
  | .mul a b, I, h => by
    simp only [encl] at h
    split at h
    · rename_i J K ha hb
      simp only [Option.some.injEq] at h; subst h
      exact Ival.mem_mul (encl_sound hx1 hx2 ha) (encl_sound hx1 hx2 hb)
    · simp at h
  | .div a b, I, h => by
    simp only [encl] at h
    split at h
    · rename_i J K ha hb
      simp only [Option.map_eq_some_iff] at h
      obtain ⟨L, hL, rfl⟩ := h
      simp only [AExpr.eval, div_eq_mul_inv]
      exact Ival.mem_mul (encl_sound hx1 hx2 ha) (Ival.mem_inv hL (encl_sound hx1 hx2 hb))
    · simp at h
  | .neg a, I, h => by
    simp only [encl, Option.map_eq_some_iff] at h
    obtain ⟨J, hJ, rfl⟩ := h
    obtain ⟨a1, a2⟩ := encl_sound hx1 hx2 hJ
    simp only [Ival.Mem, AExpr.eval, Rat.cast_neg]
    constructor <;> linarith
  | .inv a, I, h => by
    simp only [encl, Option.bind_eq_some_iff] at h
    obtain ⟨J, hJ, hI⟩ := h
    exact Ival.mem_inv hI (encl_sound hx1 hx2 hJ)
  | .pow a n, I, h => by
    simp only [encl, Option.map_eq_some_iff] at h
    obtain ⟨J, hJ, rfl⟩ := h
    exact Ival.mem_pow n (encl_sound hx1 hx2 hJ)
  | .app f a, I, h => by
    simp only [encl, Option.bind_eq_some_iff] at h
    obtain ⟨J, hJ, hI⟩ := h
    exact fnEncl_sound hI (encl_sound hx1 hx2 hJ)

/-! ### Deciding conditions on an interval -/

/-- Decide a condition for every `x ∈ [lo, hi]` from enclosures. -/
def condOn (lo hi : ℚ) : Cond → Bool
  | .ne e => match encl lo hi e with
    | some I => decide (0 < I.1) || decide (I.2 < 0)
    | none => false
  | .pos e => match encl lo hi e with
    | some I => decide (0 < I.1)
    | none => false
  | .nonneg e => match encl lo hi e with
    | some I => decide (0 ≤ I.1)
    | none => false
  | .lt a b => match encl lo hi (.sub b a) with
    | some I => decide (0 < I.1)
    | none => false

theorem condOn_sound {lo hi : ℚ} {ps : List ℝ} {x : ℝ} (hx1 : (lo : ℝ) ≤ x)
    (hx2 : x ≤ (hi : ℝ)) {c : Cond} (h : condOn lo hi c = true) : c.holds (x :: ps) := by
  cases c with
  | ne e =>
    simp only [condOn] at h
    split at h
    · rename_i I hI
      obtain ⟨h1, h2⟩ := encl_sound (ps := ps) hx1 hx2 hI
      simp only [Bool.or_eq_true, decide_eq_true_eq] at h
      show e.eval (x :: ps) ≠ 0
      rcases h with h | h
      · have : (0 : ℝ) < I.1 := by exact_mod_cast h
        exact (lt_of_lt_of_le this h1).ne'
      · have : (I.2 : ℝ) < 0 := by exact_mod_cast h
        exact (lt_of_le_of_lt h2 this).ne
    · simp at h
  | pos e =>
    simp only [condOn] at h
    split at h
    · rename_i I hI
      obtain ⟨h1, _⟩ := encl_sound (ps := ps) hx1 hx2 hI
      simp only [decide_eq_true_eq] at h
      have : (0 : ℝ) < I.1 := by exact_mod_cast h
      exact lt_of_lt_of_le this h1
    · simp at h
  | nonneg e =>
    simp only [condOn] at h
    split at h
    · rename_i I hI
      obtain ⟨h1, _⟩ := encl_sound (ps := ps) hx1 hx2 hI
      simp only [decide_eq_true_eq] at h
      have : (0 : ℝ) ≤ I.1 := by exact_mod_cast h
      exact le_trans this h1
    · simp at h
  | lt a b =>
    simp only [condOn] at h
    split at h
    · rename_i I hI
      obtain ⟨h1, _⟩ := encl_sound (ps := ps) hx1 hx2 hI
      simp only [decide_eq_true_eq] at h
      have : (0 : ℝ) < I.1 := by exact_mod_cast h
      show a.eval (x :: ps) < b.eval (x :: ps)
      have := lt_of_lt_of_le this h1
      simp only [AExpr.eval] at this
      linarith
    · simp at h

/-! ### Negative signs and conditions that follow from hypotheses on a piece -/

/-- Negativity established for an expression (the counterpart of `Sign`). -/
structure NSign where
  neg : Bool
  nonpos : Bool

/-- Strengthen with what the hypotheses say about `-e`. -/
def NSign.close (H : List Cond) (e : AExpr) (s : NSign) : NSign :=
  let n := s.neg || H.contains (.pos (.neg e))
  ⟨n, n || s.nonpos || H.contains (.nonneg (.neg e))⟩

/-- Negativity of an expression under hypotheses `H` (positivity from `signOf`). -/
def nsignOf (H : List Cond) : AExpr → NSign
  | .zero => ⟨false, true⟩
  | .neg a =>
    let s := signOf H a
    NSign.close H (.neg a) ⟨s.pos, s.nonneg⟩
  | .add a b =>
    let na := nsignOf H a
    let nb := nsignOf H b
    NSign.close H (.add a b)
      ⟨(na.neg && nb.nonpos) || (na.nonpos && nb.neg), na.nonpos && nb.nonpos⟩
  | .sub a b =>
    let l := H.contains (.lt a b)
    NSign.close H (.sub a b) ⟨l, l⟩
  | .mul a b =>
    let sa := signOf H a
    let sb := signOf H b
    let na := nsignOf H a
    let nb := nsignOf H b
    NSign.close H (.mul a b)
      ⟨(sa.pos && nb.neg) || (na.neg && sb.pos), (sa.nonneg && nb.nonpos) || (na.nonpos && sb.nonneg)⟩
  | .div a b =>
    let sa := signOf H a
    let sb := signOf H b
    let na := nsignOf H a
    let nb := nsignOf H b
    NSign.close H (.div a b)
      ⟨(sa.pos && nb.neg) || (na.neg && sb.pos), (sa.nonneg && nb.nonpos) || (na.nonpos && sb.nonneg)⟩
  | .inv a =>
    let na := nsignOf H a
    NSign.close H (.inv a) ⟨na.neg, na.nonpos⟩
  | .pow a n =>
    let na := nsignOf H a
    let odd := n % 2 == 1
    NSign.close H (.pow a n) ⟨odd && na.neg, odd && na.nonpos⟩
  | .app .log a =>
    let sa := signOf H a
    let l := H.contains (.lt a .one)
    NSign.close H (.app .log a) ⟨sa.pos && l, sa.nonneg && l⟩
  | e => NSign.close H e ⟨false, false⟩

/-- What an `NSign` claims about `t`. -/
def NSignOk (t : ℝ) (s : NSign) : Prop := (s.neg = true → t < 0) ∧ (s.nonpos = true → t ≤ 0)

theorem nclose_ok {ρ : List ℝ} {H : List Cond} (hH : HoldsAll ρ H) {e : AExpr} {s : NSign}
    (hs : NSignOk (e.eval ρ) s) : NSignOk (e.eval ρ) (NSign.close H e s) := by
  obtain ⟨h1, h2⟩ := hs
  have hn : (s.neg || H.contains (.pos (.neg e))) = true → e.eval ρ < 0 := by
    intro h
    rcases Bool.or_eq_true_iff.1 h with h | h
    · exact h1 h
    · have := (hH.mem _ (mem_of_contains h) : Cond.holds ρ (.pos (.neg e)))
      simp only [Cond.holds, AExpr.eval] at this; linarith
  refine ⟨hn, ?_⟩
  intro h
  simp only [NSign.close, Bool.or_eq_true] at h
  rcases h with (h | h) | h
  · exact (hn (by simpa using h)).le
  · exact h2 h
  · have := (hH.mem _ (mem_of_contains h) : Cond.holds ρ (.nonneg (.neg e)))
    simp only [Cond.holds, AExpr.eval] at this; linarith

theorem nsignOf_sound {ρ : List ℝ} {H : List Cond} (hH : HoldsAll ρ H) :
    ∀ e : AExpr, NSignOk (e.eval ρ) (nsignOf H e)
  | .zero => ⟨by simp [nsignOf], fun _ => by simp [AExpr.eval]⟩
  | .neg a => by
    obtain ⟨a1, a2, _⟩ := signOf_sound hH a
    refine nclose_ok hH ⟨fun h => ?_, fun h => ?_⟩
    · show -a.eval ρ < 0; linarith [a1 h]
    · show -a.eval ρ ≤ 0; linarith [a2 h]
  | .add a b => by
    obtain ⟨a1, a2⟩ := nsignOf_sound hH a
    obtain ⟨b1, b2⟩ := nsignOf_sound hH b
    refine nclose_ok hH ⟨fun h => ?_, fun h => ?_⟩ <;>
      simp only [Bool.or_eq_true, Bool.and_eq_true] at h
    · show a.eval ρ + b.eval ρ < 0
      rcases h with ⟨h1, h2⟩ | ⟨h1, h2⟩
      · linarith [a1 h1, b2 h2]
      · linarith [a2 h1, b1 h2]
    · show a.eval ρ + b.eval ρ ≤ 0
      linarith [a2 h.1, b2 h.2]
  | .sub a b => by
    refine nclose_ok hH ?_
    have key : H.contains (.lt a b) = true → (AExpr.sub a b).eval ρ < 0 := by
      intro h
      have := (hH.mem _ (mem_of_contains h) : Cond.holds ρ (.lt a b))
      simp only [Cond.holds] at this
      show a.eval ρ - b.eval ρ < 0; linarith
    exact ⟨key, fun h => (key h).le⟩
  | .mul a b => by
    obtain ⟨a1, a2, _⟩ := signOf_sound hH a
    obtain ⟨b1, b2, _⟩ := signOf_sound hH b
    obtain ⟨na1, na2⟩ := nsignOf_sound hH a
    obtain ⟨nb1, nb2⟩ := nsignOf_sound hH b
    refine nclose_ok hH ⟨fun h => ?_, fun h => ?_⟩ <;>
      simp only [Bool.or_eq_true, Bool.and_eq_true] at h
    · show a.eval ρ * b.eval ρ < 0
      rcases h with ⟨h1, h2⟩ | ⟨h1, h2⟩
      · exact mul_neg_of_pos_of_neg (a1 h1) (nb1 h2)
      · exact mul_neg_of_neg_of_pos (na1 h1) (b1 h2)
    · show a.eval ρ * b.eval ρ ≤ 0
      rcases h with ⟨h1, h2⟩ | ⟨h1, h2⟩
      · exact mul_nonpos_of_nonneg_of_nonpos (a2 h1) (nb2 h2)
      · exact mul_nonpos_of_nonpos_of_nonneg (na2 h1) (b2 h2)
  | .div a b => by
    obtain ⟨a1, a2, _⟩ := signOf_sound hH a
    obtain ⟨b1, b2, _⟩ := signOf_sound hH b
    obtain ⟨na1, na2⟩ := nsignOf_sound hH a
    obtain ⟨nb1, nb2⟩ := nsignOf_sound hH b
    refine nclose_ok hH ⟨fun h => ?_, fun h => ?_⟩ <;>
      simp only [Bool.or_eq_true, Bool.and_eq_true] at h
    · show a.eval ρ / b.eval ρ < 0
      rcases h with ⟨h1, h2⟩ | ⟨h1, h2⟩
      · exact div_neg_of_pos_of_neg (a1 h1) (nb1 h2)
      · exact div_neg_of_neg_of_pos (na1 h1) (b1 h2)
    · show a.eval ρ / b.eval ρ ≤ 0
      rcases h with ⟨h1, h2⟩ | ⟨h1, h2⟩
      · exact div_nonpos_of_nonneg_of_nonpos (a2 h1) (nb2 h2)
      · exact div_nonpos_of_nonpos_of_nonneg (na2 h1) (b2 h2)
  | .inv a => by
    obtain ⟨na1, na2⟩ := nsignOf_sound hH a
    exact nclose_ok hH ⟨fun h => inv_lt_zero.2 (na1 h), fun h => inv_nonpos.2 (na2 h)⟩
  | .pow a n => by
    obtain ⟨na1, na2⟩ := nsignOf_sound hH a
    refine nclose_ok hH ⟨fun h => ?_, fun h => ?_⟩ <;>
      simp only [Bool.and_eq_true, beq_iff_eq] at h
    · exact Odd.pow_neg (Nat.odd_iff.2 h.1) (na1 h.2)
    · exact Odd.pow_nonpos (Nat.odd_iff.2 h.1) (na2 h.2)
  | .app f a => by
    cases f with
    | log =>
      obtain ⟨a1, a2, _⟩ := signOf_sound hH a
      have hl : H.contains (.lt a .one) = true → a.eval ρ < 1 := fun h => by
        have := (hH.mem _ (mem_of_contains h) : Cond.holds ρ (.lt a .one))
        simpa [Cond.holds, AExpr.eval] using this
      refine nclose_ok hH ⟨fun h => ?_, fun h => ?_⟩ <;>
        simp only [Bool.and_eq_true] at h
      · exact Real.log_neg (a1 h.1) (hl h.2)
      · exact Real.log_nonpos (a2 h.1) (hl h.2).le
    | _ => exact nclose_ok hH ⟨by simp, by simp⟩
  | .var _ => nclose_ok hH ⟨by simp, by simp⟩
  | .one => nclose_ok hH ⟨by simp, by simp⟩
  | .lit _ => nclose_ok hH ⟨by simp, by simp⟩
  | .pi => nclose_ok hH ⟨by simp, by simp⟩

/-- `implied`, extended by negativity: `-e ≥ 0`, `-e > 0` and `e ≠ 0` from `e ≤ 0` / `e < 0`. -/
def negOk (H : List Cond) : Cond → Bool
  | .nonneg (.neg e) => (nsignOf H e).nonpos
  | .pos (.neg e) => (nsignOf H e).neg
  | .ne e => (nsignOf H e).neg
  | _ => false

def impliedX (H : List Cond) (c : Cond) : Bool := implied H c || negOk H c

theorem negOk_sound {ρ : List ℝ} {H : List Cond} (hH : HoldsAll ρ H) {c : Cond}
    (h : negOk H c = true) : c.holds ρ := by
  cases c with
  | nonneg e =>
    cases e with
    | neg e => show 0 ≤ -e.eval ρ; linarith [(nsignOf_sound hH e).2 h]
    | _ => simp [negOk] at h
  | pos e =>
    cases e with
    | neg e => show 0 < -e.eval ρ; linarith [(nsignOf_sound hH e).1 h]
    | _ => simp [negOk] at h
  | ne e => exact ((nsignOf_sound hH e).1 h).ne
  | lt _ _ => simp [negOk] at h

theorem impliedX_sound {ρ : List ℝ} {H : List Cond} (hH : HoldsAll ρ H) {c : Cond}
    (h : impliedX H c = true) : c.holds ρ := by
  unfold impliedX at h
  rcases Bool.or_eq_true_iff.1 h with h | h
  · exact implied_sound hH h
  · exact negOk_sound hH h

theorem HoldsAll.append {ρ : List ℝ} {A B : List Cond} (ha : HoldsAll ρ A) (hb : HoldsAll ρ B) :
    HoldsAll ρ (A ++ B) :=
  HoldsAll.of_forall fun c hc => by
    rcases List.mem_append.1 hc with hc | hc
    · exact ha.mem c hc
    · exact hb.mem c hc

theorem HoldsAll.left {ρ : List ℝ} {A B : List Cond} (h : HoldsAll ρ (A ++ B)) : HoldsAll ρ A :=
  HoldsAll.of_forall fun c hc => h.mem c (List.mem_append_left _ hc)

theorem HoldsAll.right {ρ : List ℝ} {A B : List Cond} (h : HoldsAll ρ (A ++ B)) : HoldsAll ρ B :=
  HoldsAll.of_forall fun c hc => h.mem c (List.mem_append_right _ hc)

/-- Facts about `x` on a piece `[lo, hi]`. -/
def pieceHyps (lo hi : ℚ) : List Cond :=
  (if 0 < lo then [.pos (.var 0)] else []) ++ (if 0 ≤ lo then [.nonneg (.var 0)] else []) ++
    (if hi < 0 then [.pos (.neg (.var 0))] else [])

theorem pieceHyps_holds {lo hi : ℚ} {ps : List ℝ} {x : ℝ} (h1 : (lo : ℝ) ≤ x) (h2 : x ≤ (hi : ℝ)) :
    HoldsAll (x :: ps) (pieceHyps lo hi) := by
  unfold pieceHyps
  refine HoldsAll.append (HoldsAll.append ?_ ?_) ?_ <;> split_ifs with hc <;>
    simp only [HoldsAll, Cond.holds, AExpr.eval, List.getD_cons_zero, and_true]
  · have : (0 : ℝ) < lo := by exact_mod_cast hc
    linarith
  · have : (0 : ℝ) ≤ lo := by exact_mod_cast hc
    linarith
  · have : (hi : ℝ) < 0 := by exact_mod_cast hc
    linarith

/-- A condition at every `x ∈ [lo, hi]` where `H` holds: by an enclosure, or from `H` and the
piece's own facts about `x` by the sign checkers (parameters, open endpoints). -/
def condOnH (H : List Cond) (lo hi : ℚ) (c : Cond) : Bool :=
  condOn lo hi c || impliedX (H ++ pieceHyps lo hi) c

theorem condOnH_sound {H : List Cond} {lo hi : ℚ} {ps : List ℝ} {x : ℝ} (hx1 : (lo : ℝ) ≤ x)
    (hx2 : x ≤ (hi : ℝ)) (hH : HoldsAll (x :: ps) H) {c : Cond} (h : condOnH H lo hi c = true) :
    c.holds (x :: ps) := by
  unfold condOnH at h
  rcases Bool.or_eq_true_iff.1 h with h | h
  · exact condOn_sound hx1 hx2 h
  · exact impliedX_sound (hH.append (pieceHyps_holds hx1 hx2)) h

/-- A rational from witness data `(numerator, denominator)`. -/
def ratOf (p : Int × Nat) : ℚ := mkRat p.1 p.2

/-- Every condition of `X` holds on each piece `[p, q₁], [q₁, q₂], …` of the subdivision (where
the hypotheses `H` hold). -/
def piecesOk (H X : List Cond) : ℚ → List (Int × Nat) → Bool
  | _, [] => true
  | p, q :: qs =>
    decide (p ≤ ratOf q) && X.all (condOnH H p (ratOf q)) && piecesOk H X (ratOf q) qs

/-- The right end of a subdivision. -/
def lastPt : ℚ → List (Int × Nat) → ℚ
  | p, [] => p
  | _, q :: qs => lastPt (ratOf q) qs

theorem piecesOk_sound {H X : List Cond} {ps : List ℝ} :
    ∀ {p : ℚ} {q : Int × Nat} {qs : List (Int × Nat)}, piecesOk H X p (q :: qs) = true →
      ∀ x : ℝ, (p : ℝ) ≤ x → x ≤ (lastPt p (q :: qs) : ℝ) → HoldsAll (x :: ps) H →
        ∀ c ∈ X, c.holds (x :: ps)
  | p, q, qs, h, x, h1, h2, hH, c, hc => by
    simp only [piecesOk, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at h
    obtain ⟨⟨_, hX⟩, hrest⟩ := h
    rcases le_total x (ratOf q : ℝ) with hx | hx
    · exact condOnH_sound h1 hx hH (hX c hc)
    · match qs, hrest, h2 with
      | [], _, h2 => exact condOnH_sound h1 (by simpa [lastPt] using h2) hH (hX c hc)
      | r :: rs, hrest, h2 =>
        exact piecesOk_sound hrest x hx (by simpa [lastPt] using h2) hH c hc

/-- Every condition of `X` holds at every point between the endpoints `A` and `B` where `H`
holds: `pts = [p₀, p₁, …, pₙ]` (`n ≥ 1`) subdivides `[p₀, pₙ]`, which contains rational
enclosures of both endpoints. -/
def intervalOk (H X : List Cond) (A B : AExpr) (pts : List (Int × Nat)) : Bool :=
  match pts, encl 0 0 A, encl 0 0 B with
  | p :: q :: qs, some I, some J =>
    decide (ratOf p ≤ min I.1 J.1) && decide (max I.2 J.2 ≤ lastPt (ratOf q) qs) &&
      piecesOk H X (ratOf p) (q :: qs)
  | _, _, _ => false

theorem intervalOk_sound {H X : List Cond} {A B : AExpr} {pts : List (Int × Nat)}
    (h : intervalOk H X A B pts = true) (ps : List ℝ) (x : ℝ)
    (hx : x ∈ Set.uIcc (A.eval (0 :: ps)) (B.eval (0 :: ps))) (hH : HoldsAll (x :: ps) H) :
    ∀ c ∈ X, c.holds (x :: ps) := by
  unfold intervalOk at h
  split at h
  · rename_i p q qs I J hIA hJB
    simp only [Bool.and_eq_true, decide_eq_true_eq] at h
    obtain ⟨⟨h1, h2⟩, h3⟩ := h
    obtain ⟨a1, a2⟩ := encl_sound (ps := ps) (x := 0) (by simp) (by simp) hIA
    obtain ⟨b1, b2⟩ := encl_sound (ps := ps) (x := 0) (by simp) (by simp) hJB
    have h1' := le_min_iff.1 h1
    have h2' := max_le_iff.1 h2
    have c1 : (ratOf p : ℝ) ≤ I.1 := by exact_mod_cast h1'.1
    have c2 : (ratOf p : ℝ) ≤ J.1 := by exact_mod_cast h1'.2
    have c3 : (I.2 : ℝ) ≤ lastPt (ratOf q) qs := by exact_mod_cast h2'.1
    have c4 : (J.2 : ℝ) ≤ lastPt (ratOf q) qs := by exact_mod_cast h2'.2
    have hx' := Set.mem_uIcc.1 hx
    refine piecesOk_sound h3 x ?_ ?_ hH
    · rcases hx' with ⟨l, _⟩ | ⟨l, _⟩ <;> linarith
    · show x ≤ (lastPt (ratOf q) qs : ℝ)
      rcases hx' with ⟨_, r⟩ | ⟨_, r⟩ <;> linarith
  · simp at h

/-! ### The checker -/

/-- `∫ x in A..B, f = F B - F A`: `F' = f` and `f` is continuous at every point
between the endpoints. `P` are hypotheses on the parameters, `X` the conditions
the interval decider proves on `[A, B]`, `pts` its subdivision. -/
def checkDefInt (P X : List Cond) (F f A B : AExpr) (w : Witness) (pts : List (Int × Nat)) :
    Bool :=
  A.freeOf0 && B.freeOf0 && P.all Cond.freeOf0 &&
  (X.isEmpty || intervalOk P X A B pts) &&
  condsOk (P ++ X) (dconds f) && checkIntegral (P ++ X) F f w

/-- Parameter hypotheses hold at every `x` (they do not mention it). -/
theorem HoldsAll.freeOf0 {P : List Cond} {ps : List ℝ} (hPf : ∀ c ∈ P, c.freeOf0 = true)
    (hP : HoldsAll (0 :: ps) P) (x : ℝ) : HoldsAll (x :: ps) P :=
  HoldsAll.of_forall fun c hc => Cond.holds_freeOf0 ps x 0 c (hPf c hc) (hP.mem c hc)

/-- **Definite-integral certificates.** If the checker accepts, then for all
parameters `ps` satisfying `P`,
`∫ x in A..B, f x = F B - F A` (the second fundamental theorem of calculus). -/
theorem defint_sound {P X : List Cond} {F f A B : AExpr} {w : Witness}
    {pts : List (Int × Nat)} (h : checkDefInt P X F f A B w pts = true) (ps : List ℝ)
    (hP : HoldsAll (0 :: ps) P) :
    ∫ x in A.eval (0 :: ps)..B.eval (0 :: ps), f.eval (x :: ps) =
      F.eval (B.eval (0 :: ps) :: ps) - F.eval (A.eval (0 :: ps) :: ps) := by
  unfold checkDefInt at h
  simp only [Bool.and_eq_true, Bool.or_eq_true, List.all_eq_true] at h
  obtain ⟨⟨⟨⟨⟨_, _⟩, hPf⟩, hX⟩, hf⟩, hI⟩ := h
  have hPx := HoldsAll.freeOf0 hPf hP
  have hall : ∀ x ∈ Set.uIcc (A.eval (0 :: ps)) (B.eval (0 :: ps)),
      HoldsAll (x :: ps) (P ++ X) := by
    intro x hx
    refine (hPx x).append (HoldsAll.of_forall fun c hc => ?_)
    rcases hX with hX | hX
    · rw [List.isEmpty_iff] at hX; subst hX; simp at hc
    · exact intervalOk_sound hX ps x hx (hPx x) c hc
  have hderiv : ∀ x ∈ Set.uIcc (A.eval (0 :: ps)) (B.eval (0 :: ps)),
      HasDerivAt (fun y => F.eval (y :: ps)) (f.eval (x :: ps)) x :=
    fun x hx => integral_sound hI ps x (hall x hx)
  have hcont : ContinuousOn (fun x => f.eval (x :: ps))
      (Set.uIcc (A.eval (0 :: ps)) (B.eval (0 :: ps))) := by
    intro x hx
    exact (D0_hasDerivAt ps x f (condsOk_sound (hall x hx) hf)).continuousAt.continuousWithinAt
  exact intervalIntegral.integral_eq_sub_of_hasDerivAt hderiv hcont.intervalIntegrable

/-! ### Continuity -/

/-- Functions continuous on all of `ℝ` that are not differentiable everywhere. -/
def contEverywhere : Fn → Bool
  | .sqrt => true
  | .root _ => true
  | .asin => true
  | .acos => true
  | _ => false

/-- `a · log a` or `aⁿ · log a` (`n ≥ 1`): continuous wherever `a` is (`Real.continuous_mul_log`). -/
def powOf : AExpr → AExpr → Bool
  | .pow d n, c => decide (d = c) && decide (0 < n)
  | _, _ => false

def mulLog (a b : AExpr) : Bool :=
  match b with
  | .app .log c => decide (a = c) || powOf a c
  | _ => false

theorem mulLog_spec {a b : AExpr} (h : mulLog a b = true) :
    ∃ c, b = .app .log c ∧ (a = c ∨ ∃ n, 0 < n ∧ a = .pow c n) := by
  cases b with
  | app f c =>
    cases f with
    | log =>
      refine ⟨c, rfl, ?_⟩
      simp only [mulLog, Bool.or_eq_true, decide_eq_true_eq] at h
      rcases h with h | h
      · exact Or.inl h
      · right
        cases a with
        | pow d n =>
          simp only [powOf, Bool.and_eq_true, decide_eq_true_eq] at h
          exact ⟨n, h.2, by rw [h.1]⟩
        | _ => simp [powOf] at h
    | _ => simp [mulLog] at h
  | _ => simp [mulLog] at h

/-- Where an expression is continuous (in `var 0`): like `dconds`, but `√`, roots, `arcsin`,
`arccos` and `a·log a` are continuous everywhere. -/
def ccond : AExpr → List Cond
  | .add a b => ccond a ++ ccond b
  | .sub a b => ccond a ++ ccond b
  | .mul a b => if mulLog a b then ccond a else ccond a ++ ccond b
  | .div a b => ccond a ++ ccond b ++ [.ne b]
  | .neg a => ccond a
  | .pow a _ => ccond a
  | .inv a => ccond a ++ [.ne a]
  | .app f a => ccond a ++ (if contEverywhere f then [] else fconds f a)
  | _ => []

theorem continuousAt_mulLog {ps : List ℝ} {x : ℝ} {c : AExpr}
    (hc : ContinuousAt (fun y => c.eval (y :: ps)) x) :
    ContinuousAt (fun y => c.eval (y :: ps) * Real.log (c.eval (y :: ps))) x :=
  (Continuous.continuousAt Real.continuous_mul_log).comp (f := fun y => c.eval (y :: ps)) hc

theorem ccond_cont (ps : List ℝ) (x : ℝ) :
    ∀ e : AExpr, (∀ c ∈ ccond e, c.holds (x :: ps)) →
      ContinuousAt (fun y => e.eval (y :: ps)) x
  | .var i, _ => by
    cases i with
    | zero => exact continuousAt_id
    | succ j => simpa [AExpr.eval] using continuousAt_const
  | .zero, _ => continuousAt_const
  | .one, _ => continuousAt_const
  | .lit _, _ => continuousAt_const
  | .pi, _ => continuousAt_const
  | .add a b, h => by
    have ha := ccond_cont ps x a fun c hc => h c (by simp [ccond, hc])
    have hb := ccond_cont ps x b fun c hc => h c (by simp [ccond, hc])
    exact ha.add hb
  | .sub a b, h => by
    have ha := ccond_cont ps x a fun c hc => h c (by simp [ccond, hc])
    have hb := ccond_cont ps x b fun c hc => h c (by simp [ccond, hc])
    exact ha.sub hb
  | .mul a b, h => by
    by_cases hm : mulLog a b = true
    · have ha := ccond_cont ps x a fun c hc => h c (by simp [ccond, hm, hc])
      obtain ⟨c, rfl, hac | ⟨n, hn, rfl⟩⟩ := mulLog_spec hm
      · subst hac; exact continuousAt_mulLog ha
      · have e : (fun y => (AExpr.mul (.pow c n) (.app .log c)).eval (y :: ps)) =
            fun y => c.eval (y :: ps) ^ (n - 1) *
              (c.eval (y :: ps) * Real.log (c.eval (y :: ps))) := by
          funext y
          simp only [AExpr.eval, Fn.eval]
          obtain ⟨k, rfl⟩ : ∃ k, n = k + 1 := ⟨n - 1, by omega⟩
          simp [pow_succ]; ring
        have hc := ccond_cont ps x c fun d hd => h d (by simp [ccond, hm, hd])
        rw [e]
        exact (hc.pow _).mul (continuousAt_mulLog hc)
    · have ha := ccond_cont ps x a fun c hc => h c (by simp [ccond, hm, hc])
      have hb := ccond_cont ps x b fun c hc => h c (by simp [ccond, hm, hc])
      exact ha.mul hb
  | .div a b, h => by
    have ha := ccond_cont ps x a fun c hc => h c (by simp [ccond, hc])
    have hb := ccond_cont ps x b fun c hc => h c (by simp [ccond, hc])
    have hne : b.eval (x :: ps) ≠ 0 := h (.ne b) (by simp [ccond])
    exact ha.div hb hne
  | .neg a, h => (ccond_cont ps x a fun c hc => h c (by simp [ccond, hc])).neg
  | .pow a n, h => (ccond_cont ps x a fun c hc => h c (by simp [ccond, hc])).pow n
  | .inv a, h => by
    have ha := ccond_cont ps x a fun c hc => h c (by simp [ccond, hc])
    have hne : a.eval (x :: ps) ≠ 0 := h (.ne a) (by simp [ccond])
    exact ha.inv₀ hne
  | .app f a, h => by
    have ha := ccond_cont ps x a fun c hc => h c (by simp [ccond, hc])
    have hf : ContinuousAt f.eval (a.eval (x :: ps)) := by
      by_cases hce : contEverywhere f = true
      · cases f <;> simp [contEverywhere] at hce
        · exact Real.continuous_sqrt.continuousAt
        · exact Real.continuous_arcsin.continuousAt
        · exact Real.continuous_arccos.continuousAt
        · rename_i q
          exact (Real.continuous_rpow_const (by positivity)).continuousAt
      · exact (fn_hasDerivAt (x :: ps) f a fun c hc =>
          h c (by simp [ccond, hce, hc])).continuousAt
    exact hf.comp (f := fun y => a.eval (y :: ps)) ha

/-! ### Integrable endpoint singularities -/

/-- The integrability side condition: `f ≥ 0` (`pos`) or `f ≤ 0` on the open interval. -/
def sgnCond (pos : Bool) (f : AExpr) : Cond := if pos then .nonneg f else .nonneg (.neg f)

/-- Facts about `x ∈ (A, B)`, given enclosures `I ∋ A`, `J ∋ B`. -/
def openHyps (A B : AExpr) (I J : Ival) : List Cond :=
  [.lt A (.var 0), .lt (.var 0) B] ++ (if 0 ≤ I.1 then [.pos (.var 0)] else []) ++
    (if J.2 ≤ 0 then [.pos (.neg (.var 0))] else [])

/-- `F` is continuous at the endpoint enclosed by `I`. -/
def endOk (P : List Cond) (F : AExpr) (I : Ival) : Bool := (ccond F).all (condOnH P I.1 I.2)

/-- `∫ x in A..B, f = F B - F A` for an integrand that may be singular at `A` or `B`: `A ≤ B`,
`F` is continuous at both endpoints, `F' = f` on the *open* interval (conditions decided by
enclosures or, near a singular endpoint, by the sign checkers with `A < x < B`), and `f` has
one sign there (`pos`), which makes it integrable. -/
def checkDefIntOpen (P X : List Cond) (F f A B : AExpr) (w : Witness) (pts : List (Int × Nat))
    (pos : Bool) : Bool :=
  A.freeOf0 && B.freeOf0 && P.all Cond.freeOf0 &&
  (match encl 0 0 A, encl 0 0 B with
   | some I, some J =>
     decide (I.2 ≤ J.1) && endOk P F I && endOk P F J &&
       intervalOk (P ++ openHyps A B I J) (sgnCond pos f :: X) A B pts
   | _, _ => false) &&
  checkIntegral (P ++ X) F f w

theorem endOk_cont {P : List Cond} {F A : AExpr} {I : Ival} {ps : List ℝ}
    (h : endOk P F I = true) (hI : encl 0 0 A = some I) (hP : HoldsAll (A.eval (0 :: ps) :: ps) P) :
    ContinuousAt (fun y => F.eval (y :: ps)) (A.eval (0 :: ps)) := by
  obtain ⟨a1, a2⟩ := encl_sound (ps := ps) (x := 0) (by simp) (by simp) hI
  simp only [endOk, List.all_eq_true] at h
  exact ccond_cont ps _ F fun c hc => condOnH_sound a1 a2 hP (h c hc)

/-- **Definite integrals with integrable endpoint singularities.** -/
theorem defint_open_sound {P X : List Cond} {F f A B : AExpr} {w : Witness}
    {pts : List (Int × Nat)} {pos : Bool} (h : checkDefIntOpen P X F f A B w pts pos = true)
    (ps : List ℝ) (hP : HoldsAll (0 :: ps) P) :
    ∫ x in A.eval (0 :: ps)..B.eval (0 :: ps), f.eval (x :: ps) =
      F.eval (B.eval (0 :: ps) :: ps) - F.eval (A.eval (0 :: ps) :: ps) := by
  unfold checkDefIntOpen at h
  simp only [Bool.and_eq_true, List.all_eq_true] at h
  obtain ⟨⟨⟨⟨hA, hB⟩, hPf⟩, hm⟩, hI⟩ := h
  have hPx := HoldsAll.freeOf0 hPf hP
  split at hm
  · rename_i I J hIA hJB
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hm
    obtain ⟨⟨⟨hIJ, hEA⟩, hEB⟩, hX⟩ := hm
    set a := A.eval (0 :: ps)
    set b := B.eval (0 :: ps)
    obtain ⟨a1, a2⟩ := encl_sound (ps := ps) (x := 0) (by simp) (by simp) hIA
    obtain ⟨b1, b2⟩ := encl_sound (ps := ps) (x := 0) (by simp) (by simp) hJB
    have hIJ' : (I.2 : ℝ) ≤ J.1 := by exact_mod_cast hIJ
    have hab : a ≤ b := by linarith
    have hopen : ∀ x ∈ Set.Ioo a b, ∀ c ∈ sgnCond pos f :: X, c.holds (x :: ps) := by
      intro x hx
      have hAx : A.eval (x :: ps) = a := AExpr.eval_freeOf0 ps x 0 A hA
      have hBx : B.eval (x :: ps) = b := AExpr.eval_freeOf0 ps x 0 B hB
      refine intervalOk_sound hX ps x (Set.Ioo_subset_Icc_self.trans Set.Icc_subset_uIcc hx)
        ((hPx x).append ?_)
      unfold openHyps
      refine HoldsAll.append (HoldsAll.append ?_ ?_) ?_
      · simp only [HoldsAll, Cond.holds, AExpr.eval, List.getD_cons_zero, hAx, hBx, and_true]
        exact ⟨hx.1, hx.2⟩
      · split_ifs with hc
        · simp only [HoldsAll, Cond.holds, AExpr.eval, List.getD_cons_zero, and_true]
          have : (0 : ℝ) ≤ I.1 := by exact_mod_cast hc
          linarith [hx.1]
        · trivial
      · split_ifs with hc
        · simp only [HoldsAll, Cond.holds, AExpr.eval, List.getD_cons_zero, and_true]
          have : (J.2 : ℝ) ≤ 0 := by exact_mod_cast hc
          linarith [hx.2]
        · trivial
    have hall : ∀ x ∈ Set.Ioo a b, HoldsAll (x :: ps) (P ++ X) := fun x hx =>
      (hPx x).append (HoldsAll.of_forall fun c hc => hopen x hx c (List.mem_cons_of_mem _ hc))
    have hderiv : ∀ x ∈ Set.Ioo a b,
        HasDerivAt (fun y => F.eval (y :: ps)) (f.eval (x :: ps)) x :=
      fun x hx => integral_sound hI ps x (hall x hx)
    have hcont : ContinuousOn (fun y => F.eval (y :: ps)) (Set.Icc a b) := by
      intro x hx
      rcases eq_or_lt_of_le hx.1 with hxa | hxa
      · subst hxa; exact (endOk_cont hEA hIA (hPx _)).continuousWithinAt
      rcases eq_or_lt_of_le hx.2 with hxb | hxb
      · rw [hxb]; exact (endOk_cont hEB hJB (hPx _)).continuousWithinAt
      exact (hderiv x ⟨hxa, hxb⟩).continuousAt.continuousWithinAt
    have hsg : ∀ x ∈ Set.Ioo a b, (sgnCond pos f).holds (x :: ps) :=
      fun x hx => hopen x hx _ List.mem_cons_self
    have hint : IntervalIntegrable (fun x => f.eval (x :: ps)) MeasureTheory.volume a b := by
      rw [intervalIntegrable_iff_integrableOn_Ioc_of_le hab]
      cases pos with
      | true =>
        exact intervalIntegral.integrableOn_deriv_of_nonneg hcont hderiv fun x hx => by
          simpa [sgnCond, Cond.holds] using hsg x hx
      | false =>
        have := intervalIntegral.integrableOn_deriv_of_nonneg (g := fun y => -F.eval (y :: ps))
          (g' := fun y => -f.eval (y :: ps)) hcont.neg (fun x hx => (hderiv x hx).neg)
          fun x hx => by simpa [sgnCond, Cond.holds, AExpr.eval] using hsg x hx
        simpa using this.neg
    exact intervalIntegral.integral_eq_sub_of_hasDerivAt_of_le hab hcont hderiv hint
  · simp at hm

/-! ### Limits at `+∞` and improper integrals -/

/-- The limit of an expression as `var 0 → +∞`: a finite value (an expression in the
parameters), `+∞` or `-∞`. -/
inductive Lim where
  | fin (v : AExpr)
  | top
  | bot

/-- `c · g` (or `g · c`) where `g → ±∞` (`t`: `+∞`) and `c → u` with `u ≠ 0` of known sign. -/
def scaleLim (H : List Cond) (u : AExpr) (t : Bool) : Option Lim :=
  if (signOf H u).pos then some (if t then .top else .bot)
  else if (nsignOf H u).neg then some (if t then .bot else .top)
  else none

def mulLim (H : List Cond) : Lim → Lim → Option Lim
  | .fin u, .fin v => some (.fin (.mul u v))
  | .top, .top => some .top
  | .bot, .bot => some .top
  | .top, .bot => some .bot
  | .bot, .top => some .bot
  | .fin u, .top => scaleLim H u true
  | .fin u, .bot => scaleLim H u false
  | .top, .fin u => scaleLim H u true
  | .bot, .fin u => scaleLim H u false

def invLim (H : List Cond) : Lim → Option Lim
  | .top => some (.fin .zero)
  | .bot => some (.fin .zero)
  | .fin v => if (signOf H v).ne then some (.fin (.inv v)) else none

def addLim : Lim → Lim → Option Lim
  | .fin u, .fin v => some (.fin (.add u v))
  | .top, .fin _ => some .top
  | .fin _, .top => some .top
  | .top, .top => some .top
  | .bot, .fin _ => some .bot
  | .fin _, .bot => some .bot
  | .bot, .bot => some .bot
  | _, _ => none

def negLim : Lim → Lim
  | .fin v => .fin (.neg v)
  | .top => .bot
  | .bot => .top

/-- `f (g)` for `g → l`. -/
def appLim (H : List Cond) (f : Fn) : Lim → Option Lim
  | .fin v =>
    if contEverywhere f || (fconds f v).all (implied H) then some (.fin (.app f v)) else none
  | .top =>
    match f with
    | .exp => some .top
    | .log => some .top
    | .sqrt => some .top
    | .atan => some (.fin (.div .pi (.lit 2)))
    | .root q => if 0 < q then some .top else none
    | _ => none
  | .bot =>
    match f with
    | .exp => some (.fin .zero)
    | .atan => some (.fin (.neg (.div .pi (.lit 2))))
    | _ => none

/-- The limit at `+∞` (`none`: not determined by these rules). -/
def limTop (H : List Cond) : AExpr → Option Lim
  | .var 0 => some .top
  | .var (i + 1) => some (.fin (.var (i + 1)))
  | .zero => some (.fin .zero)
  | .one => some (.fin .one)
  | .lit n => some (.fin (.lit n))
  | .pi => some (.fin .pi)
  | .add a b =>
    match limTop H a, limTop H b with
    | some l, some m => addLim l m
    | _, _ => none
  | .sub a b =>
    match limTop H a, limTop H b with
    | some l, some m => addLim l (negLim m)
    | _, _ => none
  | .neg a => (limTop H a).map negLim
  | .mul a b =>
    match limTop H a, limTop H b with
    | some l, some m => mulLim H l m
    | _, _ => none
  | .div a b =>
    match limTop H a, (limTop H b).bind (invLim H) with
    | some l, some m => mulLim H l m
    | _, _ => none
  | .inv a => (limTop H a).bind (invLim H)
  | .pow a n =>
    match n, limTop H a with
    | 0, _ => some (.fin .one)
    | k + 1, some (.fin v) => some (.fin (.pow v (k + 1)))
    | _ + 1, some .top => some .top
    | _, _ => none
  | .app f a => (limTop H a).bind (appLim H f)

open Filter Topology in
/-- What a limit claims about `g` at `+∞`. -/
def LimF (ps : List ℝ) (g : ℝ → ℝ) : Lim → Prop
  | .fin v => Tendsto g atTop (𝓝 (v.eval (0 :: ps)))
  | .top => Tendsto g atTop atTop
  | .bot => Tendsto g atTop atBot

open Filter Topology

theorem addLim_sound {ps : List ℝ} {g h : ℝ → ℝ} {l m r : Lim} (e : addLim l m = some r)
    (hg : LimF ps g l) (hh : LimF ps h m) : LimF ps (fun x => g x + h x) r := by
  cases l <;> cases m <;> simp only [addLim, Option.some.injEq, reduceCtorEq] at e <;> subst e <;>
    simp only [LimF, AExpr.eval] at hg hh ⊢
  · exact hg.add hh
  · exact hg.add_atTop hh
  · exact hg.add_atBot hh
  · exact hg.atTop_add hh
  · exact hg.atTop_add_atTop hh
  · exact hg.atBot_add hh
  · exact hg.atBot_add_atBot hh

theorem negLim_sound {ps : List ℝ} {g : ℝ → ℝ} {l : Lim} (hg : LimF ps g l) :
    LimF ps (fun x => -g x) (negLim l) := by
  cases l <;> simp only [negLim, LimF, AExpr.eval] at hg ⊢
  · exact hg.neg
  · exact tendsto_neg_atTop_atBot.comp hg
  · exact tendsto_neg_atBot_atTop.comp hg

theorem scaleLim_sound {ps : List ℝ} {H : List Cond} (hH : HoldsAll (0 :: ps) H) {u : AExpr}
    {t : Bool} {r : Lim} (e : scaleLim H u t = some r) {g h : ℝ → ℝ}
    (hg : Tendsto g atTop (𝓝 (u.eval (0 :: ps))))
    (hh : LimF ps h (if t then .top else .bot)) :
    LimF ps (fun x => g x * h x) r ∧ LimF ps (fun x => h x * g x) r := by
  unfold scaleLim at e
  by_cases hp : (signOf H u).pos = true
  · simp only [hp, ↓reduceIte] at e
    simp only [Option.some.injEq] at e; subst e
    have hC := (signOf_sound hH u).1 hp
    cases t
    · simp only [LimF, Bool.false_eq_true, ite_false] at hh ⊢
      exact ⟨hg.pos_mul_atBot hC hh, hh.atBot_mul_pos hC hg⟩
    · simp only [LimF, ite_true] at hh ⊢
      exact ⟨hg.pos_mul_atTop hC hh, hh.atTop_mul_pos hC hg⟩
  · simp only [hp, Bool.false_eq_true, ↓reduceIte] at e
    by_cases hn : (nsignOf H u).neg = true
    · simp only [hn, ↓reduceIte] at e
      simp only [Option.some.injEq] at e; subst e
      have hC := (nsignOf_sound hH u).1 hn
      cases t
      · simp only [LimF, Bool.false_eq_true, ite_false] at hh ⊢
        exact ⟨hg.neg_mul_atBot hC hh, hh.atBot_mul_neg hC hg⟩
      · simp only [LimF, ite_true] at hh ⊢
        exact ⟨hg.neg_mul_atTop hC hh, hh.atTop_mul_neg hC hg⟩
    · simp [hn] at e

theorem mulLim_sound {ps : List ℝ} {H : List Cond} (hH : HoldsAll (0 :: ps) H) {g h : ℝ → ℝ}
    {l m r : Lim} (e : mulLim H l m = some r) (hg : LimF ps g l) (hh : LimF ps h m) :
    LimF ps (fun x => g x * h x) r := by
  cases l <;> cases m <;> simp only [mulLim, Option.some.injEq] at e
  · subst e; exact hg.mul hh
  · exact (scaleLim_sound hH e hg (by simpa using hh)).1
  · exact (scaleLim_sound hH e hg (by simpa using hh)).1
  · exact (scaleLim_sound hH e hh (by simpa using hg)).2
  · subst e; exact hg.atTop_mul_atTop₀ hh
  · subst e; exact hg.atTop_mul_atBot₀ hh
  · exact (scaleLim_sound hH e hh (by simpa using hg)).2
  · subst e; exact hg.atBot_mul_atTop₀ hh
  · subst e; exact hg.atBot_mul_atBot₀ hh

theorem invLim_sound {ps : List ℝ} {H : List Cond} (hH : HoldsAll (0 :: ps) H) {g : ℝ → ℝ}
    {l r : Lim} (e : invLim H l = some r) (hg : LimF ps g l) : LimF ps (fun x => (g x)⁻¹) r := by
  cases l <;> simp only [invLim, Option.some.injEq] at e
  · split_ifs at e with hn
    simp only [Option.some.injEq] at e; subst e
    exact hg.inv₀ ((signOf_sound hH _).2.2 hn)
  · subst e; simp only [LimF, AExpr.eval]; exact hg.inv_tendsto_atTop
  · subst e; simp only [LimF, AExpr.eval]; exact hg.inv_tendsto_atBot

theorem Fn.continuousAt_of {ρ : List ℝ} {H : List Cond} (hH : HoldsAll ρ H) {f : Fn} {v : AExpr}
    (h : (contEverywhere f || (fconds f v).all (implied H)) = true) :
    ContinuousAt f.eval (v.eval ρ) := by
  rcases Bool.or_eq_true_iff.1 h with hce | h
  · cases f <;> simp [contEverywhere] at hce
    · exact Real.continuous_sqrt.continuousAt
    · exact Real.continuous_arcsin.continuousAt
    · exact Real.continuous_arccos.continuousAt
    · exact (Real.continuous_rpow_const (by positivity)).continuousAt
  · simp only [List.all_eq_true] at h
    exact (fn_hasDerivAt ρ f v fun c hc => implied_sound hH (h c hc)).continuousAt

theorem appLim_sound {ps : List ℝ} {H : List Cond} (hH : HoldsAll (0 :: ps) H) {f : Fn}
    {g : ℝ → ℝ} {l r : Lim} (e : appLim H f l = some r) (hg : LimF ps g l) :
    LimF ps (fun x => f.eval (g x)) r := by
  have hpi2 : ((AExpr.div .pi (.lit 2)).eval (0 :: ps)) = Real.pi / 2 := by
    simp [AExpr.eval]
  cases l with
  | fin v =>
    simp only [appLim] at e
    split_ifs at e with hc
    simp only [Option.some.injEq] at e; subst e
    exact (Fn.continuousAt_of hH hc).tendsto.comp hg
  | top =>
    simp only [LimF] at hg
    cases f <;> simp only [appLim, Option.some.injEq, reduceCtorEq] at e <;>
      (try subst e) <;> simp only [LimF, Fn.eval]
    · exact Real.tendsto_exp_atTop.comp hg
    · exact Real.tendsto_log_atTop.comp hg
    · exact Real.tendsto_sqrt_atTop.comp hg
    · rw [hpi2]
      exact (Real.tendsto_arctan_atTop.mono_right nhdsWithin_le_nhds).comp hg
    · rename_i q
      split_ifs at e with hq
      simp only [Option.some.injEq] at e; subst e
      exact (tendsto_rpow_atTop (by positivity)).comp hg
  | bot =>
    simp only [LimF] at hg
    cases f <;> simp only [appLim, Option.some.injEq, reduceCtorEq] at e <;>
      (try subst e) <;> simp only [LimF, Fn.eval]
    · show Tendsto (fun x => Real.exp (g x)) atTop (𝓝 0)
      exact Real.tendsto_exp_atBot.comp hg
    · have : ((AExpr.neg (.div .pi (.lit 2))).eval (0 :: ps)) = -(Real.pi / 2) := by
        simp [AExpr.eval]
      rw [this]
      exact (Real.tendsto_arctan_atBot.mono_right nhdsWithin_le_nhds).comp hg

theorem limTop_sound {ps : List ℝ} {H : List Cond} (hH : HoldsAll (0 :: ps) H) :
    ∀ {e : AExpr} {r : Lim}, limTop H e = some r → LimF ps (fun x => e.eval (x :: ps)) r
  | .var 0, r, h => by
    simp only [limTop, Option.some.injEq] at h; subst h
    exact tendsto_id
  | .var (i + 1), r, h => by
    simp only [limTop, Option.some.injEq] at h; subst h
    simp [LimF, AExpr.eval]
  | .zero, r, h => by
    simp only [limTop, Option.some.injEq] at h; subst h; exact tendsto_const_nhds
  | .one, r, h => by
    simp only [limTop, Option.some.injEq] at h; subst h; exact tendsto_const_nhds
  | .lit _, r, h => by
    simp only [limTop, Option.some.injEq] at h; subst h; exact tendsto_const_nhds
  | .pi, r, h => by
    simp only [limTop, Option.some.injEq] at h; subst h; exact tendsto_const_nhds
  | .add a b, r, h => by
    simp only [limTop] at h
    split at h
    · rename_i l m ha hb
      exact addLim_sound h (limTop_sound hH ha) (limTop_sound hH hb)
    · simp at h
  | .sub a b, r, h => by
    simp only [limTop] at h
    split at h
    · rename_i l m ha hb
      have := addLim_sound h (limTop_sound hH ha) (negLim_sound (limTop_sound hH hb))
      simpa [AExpr.eval, sub_eq_add_neg] using this
    · simp at h
  | .neg a, r, h => by
    simp only [limTop, Option.map_eq_some_iff] at h
    obtain ⟨l, hl, rfl⟩ := h
    exact negLim_sound (limTop_sound hH hl)
  | .mul a b, r, h => by
    simp only [limTop] at h
    split at h
    · rename_i l m ha hb
      exact mulLim_sound hH h (limTop_sound hH ha) (limTop_sound hH hb)
    · simp at h
  | .div a b, r, h => by
    simp only [limTop] at h
    split at h
    · rename_i l m ha hb
      simp only [Option.bind_eq_some_iff] at hb
      obtain ⟨k, hk, hi⟩ := hb
      have := mulLim_sound hH h (limTop_sound hH ha) (invLim_sound hH hi (limTop_sound hH hk))
      simpa [AExpr.eval, div_eq_mul_inv] using this
    · simp at h
  | .inv a, r, h => by
    simp only [limTop, Option.bind_eq_some_iff] at h
    obtain ⟨l, hl, hi⟩ := h
    exact invLim_sound hH hi (limTop_sound hH hl)
  | .pow a n, r, h => by
    simp only [limTop] at h
    split at h
    · simp only [Option.some.injEq] at h; subst h
      simp [LimF, AExpr.eval]
    · rename_i k v ha
      simp only [Option.some.injEq] at h; subst h
      exact (limTop_sound hH ha).pow _
    · rename_i k ha
      simp only [Option.some.injEq] at h; subst h
      exact (limTop_sound (r := .top) hH ha).atTop_pow₀ (Nat.succ_ne_zero k)
    · simp at h
  | .app f a, r, h => by
    simp only [limTop, Option.bind_eq_some_iff] at h
    obtain ⟨l, hl, ha⟩ := h
    exact appLim_sound hH ha (limTop_sound hH hl)

/-- Facts about `x ∈ (A, +∞)`, given an enclosure `I ∋ A`. -/
def topHyps (A : AExpr) (I : Ival) : List Cond :=
  [.lt A (.var 0)] ++ (if 0 ≤ I.1 then [.pos (.var 0)] else [])

/-- `∫ x in (A, +∞), f = L - F A`: `F` is continuous at `A`, `F' = f` and `f` has one sign on
`(A, +∞)` (conditions decided by the sign checkers from `A < x`), and `F → L` at `+∞` (the
limit rules `limTop`; the limit value equals `L` by `checkEq` with the witness `wl`). -/
def checkDefIntTop (P X : List Cond) (F f A L : AExpr) (w wl : Witness) (pos : Bool) : Bool :=
  A.freeOf0 && L.freeOf0 && P.all Cond.freeOf0 &&
  (match encl 0 0 A with
   | some I => endOk P F I && (sgnCond pos f :: X).all (impliedX (P ++ topHyps A I))
   | none => false) &&
  (match limTop P F with
   | some (.fin v) => checkEq P v L wl
   | _ => false) &&
  checkIntegral (P ++ X) F f w

/-- **Improper integrals over `(A, +∞)`.** -/
theorem defint_top_sound {P X : List Cond} {F f A L : AExpr} {w wl : Witness} {pos : Bool}
    (h : checkDefIntTop P X F f A L w wl pos = true) (ps : List ℝ) (hP : HoldsAll (0 :: ps) P) :
    ∫ x in Set.Ioi (A.eval (0 :: ps)), f.eval (x :: ps) =
      L.eval (0 :: ps) - F.eval (A.eval (0 :: ps) :: ps) := by
  unfold checkDefIntTop at h
  simp only [Bool.and_eq_true, List.all_eq_true] at h
  obtain ⟨⟨⟨⟨⟨hA, _⟩, hPf⟩, hm⟩, hl⟩, hI⟩ := h
  have hPx := HoldsAll.freeOf0 hPf hP
  split at hm
  · rename_i I hIA
    simp only [Bool.and_eq_true, List.all_eq_true] at hm
    obtain ⟨hE, hX⟩ := hm
    set a := A.eval (0 :: ps)
    obtain ⟨a1, _⟩ := encl_sound (ps := ps) (x := 0) (by simp) (by simp) hIA
    have hcs : ∀ x ∈ Set.Ioi a, ∀ c ∈ sgnCond pos f :: X, c.holds (x :: ps) := by
      intro x hx c hc
      have hAx : A.eval (x :: ps) = a := AExpr.eval_freeOf0 ps x 0 A hA
      refine impliedX_sound ((hPx x).append ?_) (hX c hc)
      unfold topHyps
      refine HoldsAll.append ?_ ?_
      · simp only [HoldsAll, Cond.holds, AExpr.eval, List.getD_cons_zero, hAx, and_true]
        exact hx
      · split_ifs with hc0
        · simp only [HoldsAll, Cond.holds, AExpr.eval, List.getD_cons_zero, and_true]
          have : (0 : ℝ) ≤ I.1 := by exact_mod_cast hc0
          have : a < x := hx
          linarith
        · trivial
    have hderiv : ∀ x ∈ Set.Ioi a,
        HasDerivAt (fun y => F.eval (y :: ps)) (f.eval (x :: ps)) x := fun x hx =>
      integral_sound hI ps x ((hPx x).append
        (HoldsAll.of_forall fun c hc => hcs x hx c (List.mem_cons_of_mem _ hc)))
    have hcont := (endOk_cont hE hIA (hPx a)).continuousWithinAt (s := Set.Ici a)
    split at hl
    · rename_i v hv
      have hlim : Tendsto (fun y => F.eval (y :: ps)) atTop (𝓝 (L.eval (0 :: ps))) := by
        have := limTop_sound hP hv
        simp only [LimF] at this
        rw [checkEq_sound hl (0 :: ps) hP] at this
        exact this
      have hsg : ∀ x ∈ Set.Ioi a, (sgnCond pos f).holds (x :: ps) :=
        fun x hx => hcs x hx _ List.mem_cons_self
      cases pos with
      | true =>
        exact MeasureTheory.integral_Ioi_of_hasDerivAt_of_nonneg hcont hderiv
          (fun x hx => by simpa [sgnCond, Cond.holds] using hsg x hx) hlim
      | false =>
        exact MeasureTheory.integral_Ioi_of_hasDerivAt_of_nonpos hcont hderiv
          (fun x hx => by
            have := hsg x hx
            simp only [sgnCond, Bool.false_eq_true, ite_false, Cond.holds, AExpr.eval] at this
            linarith) hlim
    · simp at hl
  · simp at hm

end Alkahest.Kernel
