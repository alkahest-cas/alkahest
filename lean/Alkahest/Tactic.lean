/-
`alkahest_check`: close real-analysis goals with the reflective kernel.

The tactic reifies the goal into the kernel's `AExpr` fragment, takes the
hypotheses in the local context that are kernel side conditions (`x ≠ 0`,
`0 < x`, `0 ≤ x`, `a < b`, and conjunctions of them), and closes the goal with
one of the kernel's soundness theorems, whose Boolean premise is evaluated by
`decide +kernel`:

* `HasDerivAt (fun y => F) f x`         — `integral_sound`
* `deriv (fun y => F) x = f`            — `deriv_sound`
* `a = b`                               — `checkEq_sound`

Nothing the tactic computes is trusted. The atom table, relations and
cofactors are data; if they are wrong the checker returns `false` and the
tactic fails. Where the witness comes from:

* `alkahest_check using w` — the witness `w : Witness` is given in the source
  (typically pasted from `alkahest_check?` or from Alkahest's Python side,
  `alkahest.experimental.lean_witness`). The proof is self-contained.
* `alkahest_check` — the tactic first computes a relation-free witness itself
  (the atom table of both sides). That closes every identity of rational
  functions in the atoms, including most derivative goals. Otherwise, if the
  option `alkahest.oracle` names a command, the tactic sends the reified goal
  to it as JSON and checks the witness it returns.
* `alkahest_check?` — as `alkahest_check`, then suggests the self-contained
  replacement (`alkahest_check using w`), like `polyrith`. Without an oracle it
  prints the query to run through `python -m alkahest.lean_oracle`.

Adding a kernel function (a new `Fn` constructor) to the reifier is one entry
in `fnTable`.
-/
import Alkahest.Kernel
import Lean.Meta.Tactic.TryThis

/-- Options for the oracle. -/
register_option alkahest.oracle : String := {
  defValue := ""
  descr := "Command (split on spaces) that `alkahest_check` runs to compute a kernel witness \
    when the relation-free witness does not suffice, e.g. `python3 -m alkahest.lean_oracle`. \
    It reads one JSON query on stdin and prints one JSON answer. Empty (the default): no oracle."
}

register_option alkahest.maxUnfold : Nat := {
  defValue := 256
  descr := "How many times `alkahest_check` may unfold definitions of the file being checked \
    while reifying one goal. A recursive definition is unfolded only where its argument is a \
    literal (`f 3 x`); past this many unfoldings the tactic stops with error E-LEAN-001."
}

namespace Alkahest.Kernel

open Lean Meta Elab Tactic
open Lean.Meta.Tactic (TryThis.addSuggestion)

deriving instance ToExpr for Fn
deriving instance ToExpr for AExpr
deriving instance ToExpr for Cond
deriving instance ToExpr for Head
deriving instance ToExpr for Atom
deriving instance ToExpr for Rel

instance : ToExpr Witness where
  toExpr w := mkApp3 (mkConst ``Witness.mk) (toExpr w.atoms) (toExpr w.rels) (toExpr w.cofs)
  toTypeExpr := mkConst ``Witness

/-! ### The function table -/

/-- Unary real functions the reifier recognises: the Mathlib constant and the
kernel `Fn` it denotes (`Fn.eval f` must unfold to exactly that constant).
A new kernel function needs one entry here. -/
def fnTable : List (Name × Fn) :=
  [(``Real.exp, .exp), (``Real.log, .log), (``Real.sin, .sin), (``Real.cos, .cos),
   (``Real.tan, .tan), (``Real.sqrt, .sqrt), (``Real.arctan, .atan),
   (``Real.arcsin, .asin), (``Real.arccos, .acos), (``Real.sinh, .sinh),
   (``Real.cosh, .cosh), (``Real.tanh, .tanh), (``Real.arsinh, .arsinh)]

/-- The constructor name of a function, as it appears in certificate data (`.exp`). -/
def Fn.ctorName (f : Fn) : String :=
  match (toExpr f).constName? with
  | some (.str _ s) => s
  | _ => "?"

/-! ### Printing data (the oracle's input and the suggestions' syntax) -/

/-- Constructor syntax, the format of certificate data: `(.add (.var 0) .one)`. -/
def AExpr.toData : AExpr → String
  | .var i => s!"(.var {i})"
  | .zero => ".zero"
  | .one => ".one"
  | .lit n => s!"(.lit {n})"
  | .pi => ".pi"
  | .add a b => s!"(.add {a.toData} {b.toData})"
  | .sub a b => s!"(.sub {a.toData} {b.toData})"
  | .mul a b => s!"(.mul {a.toData} {b.toData})"
  | .div a b => s!"(.div {a.toData} {b.toData})"
  | .neg a => s!"(.neg {a.toData})"
  | .inv a => s!"(.inv {a.toData})"
  | .pow a n => s!"(.pow {a.toData} {n})"
  | .app f a => s!"(.app .{f.ctorName} {a.toData})"

/-- Constructor syntax of a side condition. -/
def Cond.toData : Cond → String
  | .ne e => s!"(.ne {e.toData})"
  | .pos e => s!"(.pos {e.toData})"
  | .nonneg e => s!"(.nonneg {e.toData})"
  | .lt a b => s!"(.lt {a.toData} {b.toData})"

/-! ### Relation-free witnesses, computed in Lean

`tnorm` mirrors `norm` (and the Rust emitter's `Table::norm`), adding every
atom it meets to the table instead of failing on a missing one. The resulting
table is exactly what `buildNT` rebuilds: each atom's argument only mentions
earlier atoms. -/

/-- The atom table under construction. -/
structure Tbl where
  atoms : Array Atom := #[]
  nt : NTable := []

/-- The atom `(h, p)`, added if missing (`arg` is its argument as written). -/
def Tbl.atom (h : Head) (p : Poly) (arg : AExpr) : StateM Tbl Poly := do
  let p := match h with
    | .var _ | .pi => []
    | _ => p
  let s ← get
  match find h p s.nt 0 with
  | some i => return Poly.atom i
  | none =>
    set { atoms := s.atoms.push ⟨h, arg⟩, nt := s.nt ++ [(h, p)] : Tbl }
    return Poly.atom s.atoms.size

/-- An expression whose normal form is atom `i`. -/
def Tbl.atomExpr (s : Tbl) (i : Nat) : AExpr :=
  match s.atoms[i]? with
  | some ⟨.var j, _⟩ => .var j
  | some ⟨.pi, _⟩ => .pi
  | some ⟨.fn f, a⟩ => .app f a
  | some ⟨.inv, a⟩ => .inv a
  | none => .zero

/-- The inverse of a normalised polynomial (`normInv`), adding the inverse atoms it needs. -/
def Tbl.inv (p : Poly) (src : AExpr) : StateM Tbl Poly := do
  match p with
  | [] => return []
  | [(m, _)] =>
    for (i, _) in m do
      let s ← get
      match s.nt[i]? with
      | some (.inv, _) => pure ()
      | _ => discard <| Tbl.atom .inv (Poly.atom i) (s.atomExpr i)
    return (normInv (← get).nt p).getD []
  | _ => Tbl.atom .inv p src

/-- `norm`, growing the table. -/
def Tbl.norm : AExpr → StateM Tbl Poly
  | .var i => Tbl.atom (.var i) [] .zero
  | .zero => return []
  | .one => return Poly.const 1
  | .lit n => return Poly.const n
  | .pi => Tbl.atom .pi [] .zero
  | .add a b => return Poly.add (← Tbl.norm a) (← Tbl.norm b)
  | .sub a b => return Poly.sub (← Tbl.norm a) (← Tbl.norm b)
  | .mul a b => return Poly.mulS (← Tbl.norm a) (← Tbl.norm b)
  | .div a b => do
    let p ← Tbl.norm a
    let q ← Tbl.norm b
    return Poly.mulS p (← Tbl.inv q b)
  | .neg a => return Poly.neg (← Tbl.norm a)
  | .inv a => do Tbl.inv (← Tbl.norm a) a
  | .pow a n => return Poly.pow (← Tbl.norm a) n
  | .app f a => do Tbl.atom (.fn (canonFn f)) (← Tbl.norm a) a

/-- The relation-free witness: the atom table of the given expressions. -/
def autoWitness (es : List AExpr) : Witness :=
  let s := (es.forM fun e => discard (Tbl.norm e)).run {} |>.2
  ⟨s.atoms.toList, [], []⟩

/-! ### Reification -/


/-- Reification state: the atoms, i.e. the entries of the variable list `ρ`, and (inner
state) how many definitions have been unfolded so far. -/
abbrev ReifyM := StateRefT (Array Expr) (StateRefT Nat MetaM)

/-- Run a reification from no atoms and no unfoldings. -/
def ReifyM.run' {α : Type} (x : ReifyM α) : MetaM (α × Array Expr) :=
  (StateRefT'.run x #[]).run' 0

/-- The stable code of the unfolding-budget refusal (a Lean-side code, listed with the
`E-LEAN-*` row of `docs/mdbook/src/errors.md`). -/
def unfoldBudgetCode : String := "E-LEAN-001"

/-- The index of an atom, compared up to reducible defeq, added if new. -/
def atomIndex (e : Expr) : ReifyM Nat := do
  let as ← getThe (Array Expr)
  for h : i in [:as.size] do
    if ← withReducible (isDefEq as[i] e) then return i
  set (as.push e)
  return as.size

/-- A natural-number literal: raw, `OfNat.ofNat n`, or `Nat.cast` of one. -/
def natLit? (e : Expr) : Option Nat :=
  match e.rawNatLit? with
  | some n => some n
  | none =>
    if e.isAppOfArity ``OfNat.ofNat 3 then (e.getArg! 1).rawNatLit?
    else if e.isAppOfArity ``Nat.cast 3 then
      match e.getArg! 2 with
      | a => if a.isAppOfArity ``OfNat.ofNat 3 then (a.getArg! 1).rawNatLit? else a.rawNatLit?
    else none

/-- `q ≥ 1` if `e` is `(1 : ℝ) / q` with `q` a numeral (`(q : ℝ)` or `((q : ℕ) : ℝ)`). -/
def rootIndex? (e : Expr) : Option Nat :=
  if e.isAppOfArity ``HDiv.hDiv 6 && (e.getArg! 0).isConstOf ``Real &&
      natLit? (e.getArg! 4) == some 1 then
    match natLit? (e.getArg! 5) with
    | some q => if 1 ≤ q then some q else none
    | none => none
  else none

/-- Is `e` an arithmetic operation of `α = ℝ`? -/
def isRealOp (e : Expr) (n : Name) (arity : Nat) : Bool :=
  e.isAppOfArity n arity && (e.getArg! 0).isConstOf ``Real

/-- `AExpr` of a real-valued expression; anything outside the fragment is an atom. -/
partial def reify (e : Expr) : ReifyM AExpr := do
  let e ← instantiateMVars e
  if e.isConstOf ``Real.pi then return .pi
  if isRealOp e ``OfNat.ofNat 3 then
    if let some n := natLit? e then return AExpr.ofNat n
  -- `((n : ℕ) : ℝ)` is `.lit n` only for `n ≥ 2` (`.zero` / `.one` evaluate to `0` / `1`)
  if isRealOp e ``Nat.cast 3 then
    if let some n := natLit? e then
      if 2 ≤ n then return .lit n
  if isRealOp e ``HAdd.hAdd 6 then return .add (← reify (e.getArg! 4)) (← reify (e.getArg! 5))
  if isRealOp e ``HSub.hSub 6 then return .sub (← reify (e.getArg! 4)) (← reify (e.getArg! 5))
  if isRealOp e ``HMul.hMul 6 then return .mul (← reify (e.getArg! 4)) (← reify (e.getArg! 5))
  if isRealOp e ``HDiv.hDiv 6 then return .div (← reify (e.getArg! 4)) (← reify (e.getArg! 5))
  if isRealOp e ``Neg.neg 3 then return .neg (← reify (e.getArg! 2))
  if isRealOp e ``Inv.inv 3 then return .inv (← reify (e.getArg! 2))
  if isRealOp e ``HPow.hPow 6 && (e.getArg! 1).isConstOf ``Nat then
    if let some n := natLit? (e.getArg! 5) then return .pow (← reify (e.getArg! 4)) n
  -- `x ^ (1 / q)` (`Real.rpow`) is the kernel's root `x ^ (1/q)` (`Fn.eval (.root q)`); the
  -- exponent may be spelled `1 / q` or `1 / (q : ℕ)`.
  if isRealOp e ``HPow.hPow 6 && (e.getArg! 1).isConstOf ``Real then
    if let some q := rootIndex? (e.getArg! 5) then
      return .app (.root q) (← reify (e.getArg! 4))
  if e.isAppOfArity ``Real.log 1 && (e.getArg! 0).isAppOfArity ``abs 4 then
    return .app .logabs (← reify ((e.getArg! 0).getArg! 3))
  if let some c := e.getAppFn.constName? then
    if e.getAppNumArgs == 1 then
      if let some (_, f) := fnTable.find? (·.1 == c) then
        return .app f (← reify (e.getArg! 0))
    -- A definition of the file being checked (a user's `def f (x : ℝ) := …`) is unfolded, so
    -- goals may be stated about named functions; library constants stay atoms.
    -- `unfoldDefinition?` unfolds a structurally recursive definition one step, and only
    -- where its match reduces (`f 3 x`, `f (n + 1) x`; `f n x` stays an atom); definitions
    -- by well-founded recursion are irreducible and stay atoms. Each unfolding counts
    -- against `alkahest.maxUnfold`, so a recursion at a large argument, or one whose
    -- unfolding grows exponentially (`f (n+1) x = f n x + f n x`), is refused (E-LEAN-001)
    -- rather than unfolded without end. Nothing here is trusted: the closing `isDefEq` of
    -- the kernel's statement against the goal, and the kernel itself, re-check the unfolding.
    if (← getEnv).getModuleIdxFor? c |>.isNone then
      if let some e' ← unfoldDefinition? e then
        let n ← getThe Nat
        let budget := alkahest.maxUnfold.get (← getOptions)
        if n ≥ budget then
          throwError "alkahest_check [{unfoldBudgetCode}]: unfolding `{c}` would exceed \
            {budget} unfoldings of definitions of this file (`set_option alkahest.maxUnfold`). \
            A recursive definition at a large literal argument, or one whose unfolding grows \
            exponentially, is not reified; state the goal about a closed form instead."
        modifyThe Nat (· + 1)
        return ← reify e'.headBeta
  return .var (← atomIndex e)

/-- Is `e` the real literal `0`? -/
def isZeroLit (e : Expr) : Bool :=
  isRealOp e ``OfNat.ofNat 3 && natLit? e == some 0

/-- Side conditions stated by a hypothesis of type `t` with proof `pf` (conjunctions split). -/
partial def reifyCond (t pf : Expr) : ReifyM (List (Cond × Expr)) := do
  let t ← whnfR (← instantiateMVars t)
  if t.isAppOfArity ``And 2 then
    let (a, b) := (t.getArg! 0, t.getArg! 1)
    return (← reifyCond a (mkApp3 (mkConst ``And.left) a b pf)) ++
      (← reifyCond b (mkApp3 (mkConst ``And.right) a b pf))
  let real (i : Nat) := (t.getArg! i).isConstOf ``Real
  let one (c : Cond) : ReifyM (List (Cond × Expr)) := return [(c, pf)]
  if t.isAppOfArity ``Ne 3 && real 0 && isZeroLit (t.getArg! 2) then
    return ← one (.ne (← reify (t.getArg! 1)))
  if t.isAppOfArity ``Not 1 then
    let u ← whnfR (t.getArg! 0)
    if u.isAppOfArity ``Eq 3 && (u.getArg! 0).isConstOf ``Real && isZeroLit (u.getArg! 2) then
      return ← one (.ne (← reify (u.getArg! 1)))
  if t.isAppOfArity ``LT.lt 4 && real 0 then
    let (a, b) := (t.getArg! 2, t.getArg! 3)
    if isZeroLit a then return ← one (.pos (← reify b))
    return ← one (.lt (← reify a) (← reify b))
  if t.isAppOfArity ``GT.gt 4 && real 0 then
    let (a, b) := (t.getArg! 2, t.getArg! 3)
    if isZeroLit b then return ← one (.pos (← reify a))
    return ← one (.lt (← reify b) (← reify a))
  if t.isAppOfArity ``LE.le 4 && real 0 && isZeroLit (t.getArg! 2) then
    return ← one (.nonneg (← reify (t.getArg! 3)))
  if t.isAppOfArity ``GE.ge 4 && real 0 && isZeroLit (t.getArg! 3) then
    return ← one (.nonneg (← reify (t.getArg! 2)))
  return []

/-! ### Goals -/

/-- Which checker a goal goes to. -/
inductive GoalKind where
  /-- `HasDerivAt (fun y => F) f x` -/
  | hasDeriv
  /-- `deriv (fun y => F) x = f` -/
  | deriv
  /-- `a = b` -/
  | eq
  deriving BEq

/-- A reified goal: the kind, the two `AExpr`s (`F`, `f` or `lhs`, `rhs`), the
atoms `ρ` (for derivative goals `ρ[0]` is the point), and the side conditions
with their proofs. -/
structure Reified where
  kind : GoalKind
  lhs : AExpr
  rhs : AExpr
  atoms : Array Expr
  hyps : List (Cond × Expr)

/-- `fun y => F` as a lambda body with the bound variable as atom 0. -/
def reifyFun (fn : Expr) : ReifyM AExpr := do
  let fn ← instantiateMVars fn
  let fn ← if fn.isLambda then pure fn else etaExpand fn
  lambdaTelescope fn fun ys body => do
    unless ys.size == 1 do throwError "alkahest_check: expected a function of one real variable"
    let y := ys[0]!
    set #[y]
    let a ← reify body
    let as ← getThe (Array Expr)
    for h : i in [1:as.size] do
      if as[i].containsFVar y.fvarId! then
        throwError "alkahest_check: the subterm{indentExpr as[i]}\ndepends on the variable \
          but is outside the kernel fragment (polynomial arithmetic, `⁻¹`, `/`, `^ n`, \
          and the functions of `Alkahest.Kernel.fnTable`)"
    return a

/-- Reify a goal type: the kind and the two sides. -/
def reifyTarget (t : Expr) : ReifyM (GoalKind × AExpr × AExpr) := do
  if t.isAppOf ``HasDerivAt && t.getAppNumArgs ≥ 3 then
    let args := t.getAppArgs
    let (fn, f', x) := (args[args.size - 3]!, args[args.size - 2]!, args[args.size - 1]!)
    unless (← inferType x).isConstOf ``Real do
      throwError "alkahest_check: `HasDerivAt` goals must be about real functions of a real variable"
    let F ← reifyFun fn
    modify fun (as : Array Expr) => as.set! 0 x
    return (.hasDeriv, F, ← reify f')
  if t.isAppOfArity ``Eq 3 && (t.getArg! 0).isConstOf ``Real then
    let (a, b) := (t.getArg! 1, t.getArg! 2)
    if a.isAppOf ``deriv && a.getAppNumArgs ≥ 2 then
      let args := a.getAppArgs
      let (fn, x) := (args[args.size - 2]!, args[args.size - 1]!)
      let F ← reifyFun fn
      modify fun (as : Array Expr) => as.set! 0 x
      return (.deriv, F, ← reify b)
    let l ← reify a
    return (.eq, l, ← reify b)
  throwError "alkahest_check: unsupported goal{indentExpr t}\nExpected `HasDerivAt (fun x => F) f x`, \
    `deriv (fun x => F) x = f`, or an equation of real numbers."

/-- The side conditions stated by the local hypotheses. -/
def reifyHyps : ReifyM (List (Cond × Expr)) := do
  let mut out := []
  for d in ← getLCtx do
    if d.isImplementationDetail then continue
    unless ← isProp d.type do continue
    out := out ++ (← try reifyCond d.type d.toExpr catch _ => pure [])
  return out

/-- Reify the goal and the hypotheses (hypotheses may append atoms). -/
def reifyGoal (g : MVarId) : MetaM Reified := g.withContext do
  let t ← whnfR (← instantiateMVars (← g.getType))
  let (((kind, lhs, rhs), hyps), atoms) ← ReifyM.run' (do
    let k ← reifyTarget t
    return (k, ← reifyHyps))
  return { kind, lhs, rhs, atoms, hyps }

/-! ### Building the proof -/

/-- The variable list `ρ` as a Lean list. -/
def Reified.rho (r : Reified) : MetaM Expr := mkListLit (mkConst ``Real) r.atoms.toList

/-- `ρ.tail`, the parameters of a derivative goal. -/
def Reified.params (r : Reified) : MetaM Expr := mkListLit (mkConst ``Real) (r.atoms.toList.drop 1)

/-- The hypotheses whose statement is (defeq to) the kernel's reading of their `Cond`. -/
def Reified.usableHyps (r : Reified) : MetaM (List (Cond × Expr)) := do
  let ρ ← r.rho
  r.hyps.filterM fun (c, pf) => do
    try isDefEq (mkApp2 (mkConst ``Cond.holds) ρ (toExpr c)) (← inferType pf)
    catch _ => pure false

/-- `HoldsAll ρ H` from the hypotheses' proofs. -/
def holdsAllProof (ρ : Expr) : List (Cond × Expr) → Expr
  | [] => mkConst ``True.intro
  | (c, pf) :: rest =>
    let hd := mkApp2 (mkConst ``Cond.holds) ρ (toExpr c)
    let tl := mkApp2 (mkConst ``HoldsAll) ρ (toExpr (rest.map (·.1)))
    mkApp4 (mkConst ``And.intro) hd tl pf (holdsAllProof ρ rest)

/-- The Boolean the kernel decides. -/
def checkBool (k : GoalKind) (H : List Cond) (l r : AExpr) (w : Witness) : Bool :=
  match k with
  | .eq => checkEq H l r w
  | _ => checkIntegral H l r w

/-- The `Expr` of that Boolean, with `w` given as an `Expr`. -/
def checkExpr (k : GoalKind) (H : List Cond) (l r : AExpr) (w : Expr) : Expr :=
  let c := if k == .eq then ``checkEq else ``checkIntegral
  mkApp4 (mkConst c) (toExpr H) (toExpr l) (toExpr r) w

/-- Close `g` with the soundness theorem, the Boolean premise by `decide +kernel`. -/
def closeWith (g : MVarId) (r : Reified) (hs : List (Cond × Expr)) (w : Expr) : TacticM Unit :=
  g.withContext do
  let H := hs.map (·.1)
  let ρ ← r.rho
  let ps ← r.params
  let prop ← mkEq (checkExpr r.kind H r.lhs r.rhs w) (mkConst ``Bool.true)
  let hm ← mkFreshExprMVar prop
  let rest ← try Tactic.run hm.mvarId! (evalTactic (← `(tactic| decide +kernel)))
    catch _ => throwError "alkahest_check: the kernel checker rejected the witness: \
      the claim is false, or it needs a relation or side condition the witness does not supply"
  unless rest.isEmpty do throwError "alkahest_check: internal error (decide left goals)"
  let hH := holdsAllProof ρ hs
  let (Hc, Lc, Rc) := (toExpr H, toExpr r.lhs, toExpr r.rhs)
  let pf := match r.kind with
    | .eq => mkAppN (mkConst ``checkEq_sound) #[Hc, Lc, Rc, w, hm, ρ, hH]
    | .hasDeriv =>
      mkAppN (mkConst ``integral_sound) #[Hc, Lc, Rc, w, hm, ps, r.atoms[0]!, hH]
    | .deriv =>
      mkAppN (mkConst ``deriv_sound) #[Hc, Lc, Rc, w, hm, ps, r.atoms[0]!, hH]
  let ty ← inferType pf
  unless ← isDefEq ty (← g.getType) do
    throwError "alkahest_check: the kernel's statement{indentExpr ty}\ndoes not unfold to the goal"
  g.assign pf

/-! ### Diagnostics and the oracle -/

/-- The Lean term an `AExpr` denotes over the atoms (for messages). -/
partial def AExpr.toTerm (atoms : Array Expr) : AExpr → MetaM Expr
  | .var i => do
    match atoms[i]? with
    | some a => return a
    | none => mkAppOptM ``OfNat.ofNat #[mkConst ``Real, mkRawNatLit 0, none]
  | .zero => mkAppOptM ``OfNat.ofNat #[mkConst ``Real, mkRawNatLit 0, none]
  | .one => mkAppOptM ``OfNat.ofNat #[mkConst ``Real, mkRawNatLit 1, none]
  | .lit n => mkAppOptM ``OfNat.ofNat #[mkConst ``Real, mkRawNatLit n, none]
  | .pi => return mkConst ``Real.pi
  | .add a b => do mkAppM ``HAdd.hAdd #[← a.toTerm atoms, ← b.toTerm atoms]
  | .sub a b => do mkAppM ``HSub.hSub #[← a.toTerm atoms, ← b.toTerm atoms]
  | .mul a b => do mkAppM ``HMul.hMul #[← a.toTerm atoms, ← b.toTerm atoms]
  | .div a b => do mkAppM ``HDiv.hDiv #[← a.toTerm atoms, ← b.toTerm atoms]
  | .neg a => do mkAppM ``Neg.neg #[← a.toTerm atoms]
  | .inv a => do mkAppM ``Inv.inv #[← a.toTerm atoms]
  | .pow a n => do mkAppM ``HPow.hPow #[← a.toTerm atoms, toExpr n]
  | .app f a => do
    let t ← a.toTerm atoms
    match f with
    | .logabs => mkAppM ``Real.log #[← mkAppM ``abs #[t]]
    | _ => match fnTable.find? (·.2 == f) with
      | some (c, _) => return mkApp (mkConst c) t
      | none => return t

/-- A side condition as a message. -/
def Cond.toMsg (atoms : Array Expr) : Cond → MetaM MessageData
  | .ne e => return m!"{← e.toTerm atoms} ≠ 0"
  | .pos e => return m!"0 < {← e.toTerm atoms}"
  | .nonneg e => return m!"0 ≤ {← e.toTerm atoms}"
  | .lt a b => return m!"{← a.toTerm atoms} < {← b.toTerm atoms}"

/-- The JSON query for the oracle. -/
def Reified.query (r : Reified) (hs : List (Cond × Expr)) : MetaM Json := do
  let vars ← r.atoms.toList.mapM fun a => return toString (← ppExpr a)
  let kind := match r.kind with
    | .eq => "eq"
    | _ => "deriv"
  return Json.mkObj [
    ("version", (1 : Nat)), ("kind", kind), ("vars", toJson vars),
    ("hyps", toJson (hs.map (·.1.toData))), ("lhs", r.lhs.toData), ("rhs", r.rhs.toData)]

/-- Run the configured oracle on a query; `none` if no oracle is configured. -/
def runOracle (q : Json) : TacticM (Option Json) := do
  let cmd := alkahest.oracle.get (← getOptions)
  let parts := (cmd.splitOn " ").filter (· ≠ "")
  match parts with
  | [] => return none
  | exe :: args =>
    let out ← try
        IO.Process.output { cmd := exe, args := args.toArray } (some q.compress)
      catch e => throwError "alkahest_check: could not run the oracle `{cmd}`: {e.toMessageData}"
    if out.exitCode != 0 then
      throwError "alkahest_check: the oracle `{cmd}` failed (exit {out.exitCode}):\n{out.stderr}"
    match Json.parse out.stdout with
    | .ok j => return some j
    | .error e => throwError "alkahest_check: the oracle's answer is not JSON ({e}):\n{out.stdout}"

/-- Elaborate witness source text. -/
def elabWitnessText (src : String) : TacticM Expr := do
  match Parser.runParserCategory (← getEnv) `term src with
  | .error e => throwError "alkahest_check: cannot parse the oracle's witness: {e}"
  | .ok stx =>
    let w ← Term.elabTermEnsuringType stx (mkConst ``Witness)
    Term.synthesizeSyntheticMVarsNoPostponing
    instantiateMVars w

/-- The command line that answers a query offline. -/
def offlineHint (q : Json) : String :=
  s!"python3 -m alkahest.lean_oracle '{q.compress}'"

/-- The tactic's core. `suggest`: report the self-contained replacement. -/
def run (stx : Syntax) (wStx? : Option Term) (suggest : Bool) : TacticM Unit := do
  -- `∀ x, …` / `p → …` goals: introduce the binders (hypotheses become side conditions).
  let (_, g) ← (← getMainGoal).intros
  replaceMainGoal [g]
  g.withContext do
  let r ← reifyGoal g
  let hs ← r.usableHyps
  let H := hs.map (·.1)
  if let some wStx := wStx? then
    let w ← Term.elabTermEnsuringType wStx (mkConst ``Witness)
    Term.synthesizeSyntheticMVarsNoPostponing
    closeWith g r hs (← instantiateMVars w)
    replaceMainGoal []
    return
  -- Domain conditions of `F` must follow from the hypotheses whatever the witness.
  if r.kind != .eq then
    let missing := (dconds r.lhs).filter fun c => !implied H c
    unless missing.isEmpty do
      let msgs ← missing.mapM fun c => (Cond.toMsg r.atoms c : MetaM _)
      throwError "alkahest_check: the function is differentiable here only under side conditions \
        that do not follow from the hypotheses; add them to the context:{indentD (MessageData.joinSep msgs Format.line)}"
  -- 1. The relation-free witness, computed here.
  let es := match r.kind with
    | .eq => [r.lhs, r.rhs]
    | _ => [D 0 r.lhs, r.rhs]
  let auto := autoWitness es
  if checkBool r.kind H r.lhs r.rhs auto then
    closeWith g r hs (toExpr auto)
    replaceMainGoal []
    if suggest then
      TryThis.addSuggestion stx { suggestion := "alkahest_check" }
        (header := "Try this (no oracle needed, the relation-free witness suffices): ")
    return
  -- 2. The oracle.
  let q ← r.query hs
  match ← runOracle q with
  | none =>
    if suggest then
      logInfo m!"alkahest_check?: no oracle is configured. Compute the witness with\n  \
        {offlineHint q}\nand paste `alkahest_check using <witness>`, or \
        `set_option alkahest.oracle \"python3 -m alkahest.lean_oracle\"`."
    throwError "alkahest_check: the identity needs relations (`sin² + cos² = 1`, `u·u⁻¹ = 1`, \
      addition formulas, …) or is false. Supply a witness with `alkahest_check using w`; \
      `alkahest_check?` prints the oracle query. Query:\n{q.compress}"
  | some ans =>
    let ok := (ans.getObjValAs? Bool "ok").toOption.getD false
    unless ok do
      let detail := (ans.getObjValAs? String "detail").toOption.getD "no witness"
      let missing := (ans.getObjValAs? (List String) "missing").toOption.getD []
      let extra := if missing.isEmpty then "" else s!"\nmissing side conditions: {missing}"
      throwError "alkahest_check: the oracle found no witness ({detail}){extra}"
    let some src := (ans.getObjValAs? String "witness").toOption
      | throwError "alkahest_check: the oracle's answer has no `witness`"
    let w ← elabWitnessText src
    closeWith g r hs w
    replaceMainGoal []
    if suggest then
      TryThis.addSuggestion stx { suggestion := .string s!"alkahest_check using {src}" }

/-- `alkahest_check` closes `HasDerivAt (fun x => F) f x`, `deriv (fun x => F) x = f`
and equations of real expressions by Alkahest's reflective kernel (`decide +kernel`).
`alkahest_check using w` uses the given witness; without `using` the tactic tries
its own relation-free witness, then the oracle named by `set_option alkahest.oracle`. -/
syntax (name := alkahestCheck) "alkahest_check" (" using " term)? : tactic

/-- `alkahest_check?` runs `alkahest_check` and suggests the self-contained
replacement `alkahest_check using w`, or prints the oracle query. -/
syntax (name := alkahestCheckQ) "alkahest_check?" : tactic

elab_rules : tactic
  | `(tactic| alkahest_check%$tk $[using $w]?) => run tk w false

elab_rules : tactic
  | `(tactic| alkahest_check?%$tk) => run tk none true

end Alkahest.Kernel
