/-
Top-level checkers and their soundness theorems.

* `checkEq H lhs rhs w`: `lhs = rhs` holds wherever the hypotheses `H` hold,
  because `lhs - rhs = Σ cᵢ·(Lᵢ - Rᵢ)` as polynomials in the atoms of `w`,
  every relation `Lᵢ = Rᵢ` holds under its side conditions, and those side
  conditions follow from `H` (`checkEq_sound`).
* `checkIntegral H F f w`: `F' = f` on the domain `H` — `D 0 F` is computed
  by the kernel, its differentiability conditions are implied by `H`, and
  `D 0 F = f` is checked by `checkEq` (`integral_sound`).

All checkers return `Bool` and are evaluated by `decide +kernel` (default) or,
opt-in, by `native_decide`.
-/
import Alkahest.Kernel.Norm
import Alkahest.Kernel.Sign
import Alkahest.Kernel.Deriv
import Alkahest.Kernel.Rel

namespace Alkahest.Kernel

/-- The polynomial of a cofactor. -/
def Cof.toPoly (c : Cof) : Poly := Poly.ofTerms (c.map fun t => (t.1, mkRat t.2.1 t.2.2))

/-- Certificate data for an identity: atom table, relations, one cofactor per relation. -/
structure Witness where
  atoms : List Atom
  rels : List Rel
  cofs : List Cof

/-- The generator `lhs - rhs` of a relation. -/
def relPoly (NT : NTable) (r : Rel) : Option Poly :=
  match norm NT r.lhs, norm NT r.rhs with
  | some p, some q => some (Poly.sub p q)
  | _, _ => none

/-- The cofactors certifying a congruence's argument equality (`[]` for other relations). -/
def Rel.cofs : Rel → List Cof
  | .congr _ _ _ cs => cs
  | _ => []

/-- A congruence `f a = f b` is admissible when `a - b` is the combination `s` of the
relations after it; every other relation is. -/
def congrOk (NT : NTable) (r : Rel) (s : Option Poly) : Bool :=
  match r with
  | .congr _ a b _ =>
    match norm NT a, norm NT b, s with
    | some p, some q, some s => (Poly.sub (Poly.sub p q) s).isEmpty
    | _, _, _ => false
  | _ => true

/-- `Σ cᵢ·gᵢ` (missing trailing cofactors are `0`). -/
def combo (NT : NTable) : List Rel → List Cof → Option Poly
  | [], _ => some []
  | _ :: _, [] => some []
  | r :: rs, c :: cs =>
    match relPoly NT r, combo NT rs cs with
    | some g, some s => some (Poly.add (Poly.mulS c.toPoly g) s)
    | _, _ => none

/-- Every congruence is certified by the relations *after* it, so the certified equalities
are well founded. Each one's combination is computed once; for other relations the
(lazily evaluated) combination is never forced. -/
def congrsOk (NT : NTable) : List Rel → Bool
  | [] => true
  | r :: rs => congrOk NT r (combo NT rs r.cofs) && congrsOk NT rs

/-- Side conditions of all relations. -/
def relConds : List Rel → List Cond
  | [] => []
  | r :: rs => r.conds ++ relConds rs

/-- `lhs = rhs` under `H`, by the witness. -/
def checkEq (H : List Cond) (lhs rhs : AExpr) (w : Witness) : Bool :=
  condsOk H (relConds w.rels) &&
  match buildNT w.atoms with
  | none => false
  | some NT =>
    congrsOk NT w.rels &&
    match norm NT lhs, norm NT rhs, combo NT w.rels w.cofs with
    | some p, some q, some s => (Poly.sub (Poly.sub p q) s).isEmpty
    | _, _, _ => false

theorem relConds_mem {r : Rel} {c : Cond} : ∀ {rs : List Rel}, r ∈ rs → c ∈ r.conds →
    c ∈ relConds rs
  | [], h, _ => by simp at h
  | s :: rs, h, hc => by
    rcases List.mem_cons.1 h with rfl | h
    · simp [relConds, hc]
    · simp [relConds, relConds_mem h hc]

/-- Every relation of a list holds at `ρ`. -/
def RelsHold (ρ : List ℝ) (rs : List Rel) : Prop := ∀ r ∈ rs, r.lhs.eval ρ = r.rhs.eval ρ

theorem combo_sound {ρ vals : List ℝ} {NT : NTable} (hG : Good ρ vals NT) :
    ∀ {rs : List Rel} {cs : List Cof} {s : Poly}, RelsHold ρ rs →
      combo NT rs cs = some s → s.eval vals = 0
  | [], _, s, _, h => by simp [combo] at h; subst h; rfl
  | _ :: _, [], _, _, h => by simp [combo] at h; subst h; rfl
  | r :: rs, c :: cs, s, hR, h => by
    unfold combo at h
    split at h
    · rename_i g s' hg hs
      simp at h; subst h
      have hr : r.lhs.eval ρ = r.rhs.eval ρ := hR r List.mem_cons_self
      have hg0 : g.eval vals = 0 := by
        unfold relPoly at hg
        split at hg
        · rename_i p q hp hq
          simp at hg; subst hg
          rw [Poly.eval_sub, norm_sound hG hp, norm_sound hG hq, hr, sub_self]
        · simp at hg
      have hs0 : s'.eval vals = 0 :=
        combo_sound hG (fun r' hr' => hR r' (List.mem_cons_of_mem _ hr')) hs
      rw [Poly.eval_add, Poly.eval_mulS, hg0, hs0]; ring
    · simp at h

/-- The relations hold under their side conditions, each congruence by the ones after it. -/
theorem congrsOk_sound {ρ vals : List ℝ} {NT : NTable} (hG : Good ρ vals NT) :
    ∀ {rs : List Rel}, (∀ c ∈ relConds rs, c.holds ρ) → congrsOk NT rs = true → RelsHold ρ rs
  | [], _, _ => by intro r hr; simp at hr
  | r :: rs, hc, h => by
    simp only [congrsOk, Bool.and_eq_true] at h
    obtain ⟨hk, h⟩ := h
    have hR : RelsHold ρ rs :=
      congrsOk_sound hG (fun d hd => hc d (by simp [relConds, hd])) h
    -- a congruence's argument equality, from the relations after it
    have hcg : ∀ f a b ds, r = .congr f a b ds → a.eval ρ = b.eval ρ := by
      intro f a b ds hr
      subst hr
      simp only [congrOk, Rel.cofs] at hk
      split at hk
      · rename_i p q t hp hq ht
        have h0 : Poly.sub (Poly.sub p q) t = [] := List.isEmpty_iff.1 hk
        have := congrArg (Poly.eval vals) h0
        rw [Poly.eval_sub, Poly.eval_sub, norm_sound hG hp, norm_sound hG hq,
          combo_sound hG hR ht] at this
        simp at this
        linarith
      · simp at hk
    have hr : r.lhs.eval ρ = r.rhs.eval ρ :=
      Rel.sound ρ r (fun d hd => hc d (relConds_mem List.mem_cons_self hd)) hcg
    intro r' hr'
    rcases List.mem_cons.1 hr' with rfl | hr'
    · exact hr
    · exact hR r' hr'

theorem checkEq_sound {H : List Cond} {lhs rhs : AExpr} {w : Witness}
    (h : checkEq H lhs rhs w = true) (ρ : List ℝ) (hH : HoldsAll ρ H) :
    lhs.eval ρ = rhs.eval ρ := by
  unfold checkEq at h
  simp only [Bool.and_eq_true] at h
  obtain ⟨hc, h⟩ := h
  have hrc := condsOk_sound hH hc
  split at h
  · simp at h
  · rename_i NT hNT
    have hG := buildNT_good (ρ := ρ) hNT
    simp only [Bool.and_eq_true] at h
    obtain ⟨hk, h⟩ := h
    have hR := congrsOk_sound hG hrc hk
    split at h
    · rename_i p q s hp hq hs
      have h0 : Poly.sub (Poly.sub p q) s = [] := List.isEmpty_iff.1 h
      have := congrArg (Poly.eval (atomVals ρ w.atoms)) h0
      rw [Poly.eval_sub, Poly.eval_sub, norm_sound hG hp, norm_sound hG hq,
        combo_sound hG hR hs] at this
      simp at this
      linarith
    · simp at h

/-- `F' = f` on the domain `H`. -/
def checkIntegral (H : List Cond) (F f : AExpr) (w : Witness) : Bool :=
  condsOk H (dconds F) && checkEq H (D 0 F) f w

/-- **Integration certificates.** If the checker accepts, `F` is an antiderivative
of `f` at every point `x` (parameters `ps`) where the hypotheses `H` hold. -/
theorem integral_sound {H : List Cond} {F f : AExpr} {w : Witness}
    (h : checkIntegral H F f w = true) (ps : List ℝ) (x : ℝ) (hH : HoldsAll (x :: ps) H) :
    HasDerivAt (fun y => F.eval (y :: ps)) (f.eval (x :: ps)) x := by
  unfold checkIntegral at h
  simp only [Bool.and_eq_true] at h
  have hd := D0_hasDerivAt ps x F (condsOk_sound hH h.1)
  rw [checkEq_sound h.2 (x :: ps) hH] at hd
  exact hd

/-- **Derivative certificates** (ODE residuals): `(d/dx) F = G` on the domain `H`. -/
theorem deriv_sound {H : List Cond} {F G : AExpr} {w : Witness}
    (h : checkIntegral H F G w = true) (ps : List ℝ) (x : ℝ) (hH : HoldsAll (x :: ps) H) :
    deriv (fun y => F.eval (y :: ps)) x = G.eval (x :: ps) :=
  (integral_sound h ps x hH).deriv

/-- Each expression is the derivative (in `var 0`, at `x`) of the one before it. -/
@[reducible] def Chain (ps : List ℝ) (x : ℝ) : List AExpr → Prop
  | [a, b] => HasDerivAt (fun y => a.eval (y :: ps)) (b.eval (x :: ps)) x
  | a :: b :: c :: rest =>
    HasDerivAt (fun y => a.eval (y :: ps)) (b.eval (x :: ps)) x ∧ Chain ps x (b :: c :: rest)
  | _ => True

/-- Every link of a derivative chain checks, each with its own witness. -/
def chainOk (H : List Cond) : List AExpr → List Witness → Bool
  | [a, b], w :: _ => checkIntegral H a b w
  | a :: b :: c :: rest, w :: ws => checkIntegral H a b w && chainOk H (b :: c :: rest) ws
  | [_], _ => true
  | [], _ => true
  | _ :: _ :: _, [] => false

theorem chainOk_sound {H : List Cond} (ps : List ℝ) (x : ℝ) (hH : HoldsAll (x :: ps) H) :
    ∀ {Ss : List AExpr} {ws : List Witness}, chainOk H Ss ws = true → Chain ps x Ss
  | [], _, _ => trivial
  | [_], _, _ => trivial
  | [_, _], [], h => by simp [chainOk] at h
  | [_, _], w :: _, h => integral_sound (by simpa [chainOk] using h) ps x hH
  | _ :: _ :: _ :: _, [], h => by simp [chainOk] at h
  | a :: b :: c :: rest, w :: ws, h => by
    simp only [chainOk, Bool.and_eq_true] at h
    exact ⟨integral_sound h.1 ps x hH, chainOk_sound ps x hH h.2⟩

/-- An ODE solution: `Ss = [S, S', …, S⁽ⁿ⁾]` is a derivative chain and the
equation with `Sₖ` substituted for `y⁽ᵏ⁾`, `E`, vanishes. -/
def checkOde (H : List Cond) (Ss : List AExpr) (ws : List Witness) (E : AExpr) (w : Witness) :
    Bool :=
  chainOk H Ss ws && checkEq H E .zero w

/-- **ODE solution certificates.** On the domain `H`, each `Sₖ₊₁` is the
derivative of `Sₖ`, and the substituted equation `E` is identically zero. -/
theorem ode_sound {H : List Cond} {Ss : List AExpr} {ws : List Witness} {E : AExpr}
    {w : Witness} (h : checkOde H Ss ws E w = true) (ps : List ℝ) (x : ℝ)
    (hH : HoldsAll (x :: ps) H) : Chain ps x Ss ∧ E.eval (x :: ps) = 0 := by
  unfold checkOde at h
  simp only [Bool.and_eq_true] at h
  exact ⟨chainOk_sound ps x hH h.1, checkEq_sound h.2 (x :: ps) hH⟩

end Alkahest.Kernel
